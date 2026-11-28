"""EventPFN v9 network and loss (spec section 5; Task 24).

Net(cfg): ClaimPool (5.2) turns each token's claims into one vector; a body of pre-norm blocks with fused attention,
the mask of 5.4 and two-coordinate rotary encoding (5.6); a head with `bins` logits per question (5.7).
EvidenceAttention (5.2a) replaces softmax attention inside ClaimPool and in the question's read of its target claims
when cfg["evidence"] is not "off"; ErrorCovariance (5.2a, "cov") measures the noise kernel of the numeric sources in
context. loss(): smoothed log loss plus exact CRPS on the bars, each divided by its running mean.

Pass contract (scripts/v9/PASS_CONTRACT.md is the reference; one pass, numpy; what Task 23's memory.build +
memory.questions must return; T memory tokens,
C memory claims, Q questions, Cq question claims, S sources, R native rows, Lc lead classes, F = CLAIM_FIELDS):
    t_end      float64 ()          window end, days (times below are absolute days on the same clock)
    t_issue    float64 (T,)        memory tokens in issue-time order
    t_about    float64 (T,)        row / span midpoint / interval midpoint / = t_issue for a profile token
    tier       int64   (T,)        token kind, KINDS below
    is_tail    bool    (T,)        issued after t0 = t_end - tail (causal part of 5.4)
    claim      float32 (C, F)      claims in the pass frame
    owner      int64   (C,)        memory token of each claim
    src        int64   (C,)        source index in [0, S), -1 for none
    n_src      int                 S
    code_seed  int                 seed of this world's source codes (pretraining); optional
    codes      float32 (S, CODE_DIM) fixed per real source (fine-tuning); used instead of code_seed when present
    q_issue    float64 (Q,)        question issue times (rows of the tail; the last row always present)
    q_about    float64 (Q,)        target midpoints
    q_claim    float32 (Cq, F)     question claims: target, path, after-period, records, last values
    q_owner    int64   (Cq,)       question of each claim
    q_src      int64   (Cq,)       source index, -1 for none
    q_target   bool    (Cq,)       claim is about the question's target interval (read by EvidenceAttention)
    q_lead     int64   (Q,)        lead class of the question's horizon, in [0, Lc)
    q_fc       float32 (Q, S)      each source's most recent visible forecast of the target (NaN when none)
    z, zmask   float32/bool (Q, M) targets in the pass (or question) frame; M = 1 until re-runs
    err        float32 (R, S, Lc)  outcome error of source s at lead class l arriving at native row r (NaN: none)
    err_row    int64   (R,)        memory token index of native row r
    err_corr   float32 (S, S, Lc)  synthetic worlds only: pairwise error correlation (NaN unknown), noise loss
    q_err_corr float32 (Q, S, S)   the same per question (Task 14 fix round 1; preferred when present)
collate(passes) pads and buckets these into the batch dict Net.forward reads.

DDP: every parameter of every mode takes part in every forward (empty sets run masked rather than being skipped),
so DistributedDataParallel(find_unused_parameters=False) is right for all modes. The only state outside
parameters is the RunningMean buffer of the loss, which all-reduces when torch.distributed is initialised.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
KINDS = {"row": 0, "mid": 1, "far": 2, "profile": 3, "statement": 4}
QUESTION_KIND = 5
CODE_DIM = 16
JITTER = 1e-4
MIN_BUCKET = 4
EVIDENCE = ("off", "null", "ridge", "diag", "full", "cov")


def _claim_fields():
    """C_FIELDS from Task 23's memory module (scripts/v9/PASS_CONTRACT.md), else the claim set's, else 32 until one
    exists; cfg["claim_fields"] overrides."""
    import importlib
    for mod in ("eventpfn.memory", "eventpfn.claims"):
        try:
            return int(importlib.import_module(mod).C_FIELDS)
        except Exception:
            pass
    return 32


CLAIM_FIELDS = _claim_fields()


def load_cfg(path=None):
    p = Path(path) if path else HERE.parent / "configs" / "model_v2.json"
    if not p.is_absolute() and not p.exists():
        p = HERE / p
    cfg = json.loads(Path(p).read_text())
    cfg.setdefault("arch", "v1")
    cfg.setdefault("evidence_softmax", 0.0)
    cfg.setdefault("claim_fields", CLAIM_FIELDS)
    cfg.setdefault("density_nll", False)
    cfg.setdefault("fixed_loss_weights", False)
    cfg.setdefault("tw_crps_bound", None)
    assert cfg["evidence"] in EVIDENCE, cfg["evidence"]
    assert cfg["frame"] in ("level", "question"), cfg["frame"]
    return cfg


# ================================================================ batching

def draw_codes(seed, n, dim=CODE_DIM):
    """Source codes: random unit vectors from a seeded stream (one draw per world, spec 4.1)."""
    c = np.random.default_rng([int(seed), 0xC0DE]).standard_normal((n, dim))
    return (c / np.linalg.norm(c, axis=1, keepdims=True)).astype(np.float32)


def _buckets(owner, n_tok):
    """Claims per token and each claim's rank inside its token."""
    cnt = np.bincount(owner, minlength=n_tok)
    order = np.argsort(owner, kind="stable")
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    rank = np.empty(len(owner), np.int64)
    rank[order] = np.arange(len(owner)) - start[owner[order]]
    return cnt, rank


def collate(passes, cfg=None):
    """Pads passes into one batch. Claims are grouped into buckets of tokens with similar claim counts."""
    return to_torch(collate_np(passes, cfg))


def collate_np(passes, cfg=None, flat=False):
    """collate() before the conversion to tensors: the same dict of numpy arrays (buckets a list of dicts). The
    trainer's collate workers run this and hand the arrays over in shared memory (eventpfn9.PassStore).

    flat=True: the claims are not copied. Each bucket holds its slots, its width K and, per claim in it, its place
    (i, k), its row in the group's claims (the passes' claim / q_claim arrays one after another, in pass order) and its
    code, source and target flag; materialize() builds the padded arrays from the passes' claims on the device
    (the padding is ~2x the claims and the host's memory bandwidth is what a loaded box runs short of). The
    materialized batch equals collate()'s, tensor for tensor (tested)."""
    B = len(passes)
    Fd = passes[0]["claim"].shape[1]
    T = max(len(p["t_issue"]) for p in passes)
    Q = max(len(p["q_issue"]) for p in passes)
    S = max(1, max(int(p["n_src"]) for p in passes))
    Lc = max(p["err"].shape[2] for p in passes)
    R = max(1, max(len(p["err_row"]) for p in passes))
    M = max(p["z"].shape[1] for p in passes)
    f64 = lambda shape, v=0.0: np.full(shape, v, np.float64)
    out = {
        "t_end": np.array([p["t_end"] for p in passes], np.float64),
        "mem_t_issue": f64((B, T)), "mem_t_about": f64((B, T)), "mem_kind": np.zeros((B, T), np.int64),
        "mem_tail": np.zeros((B, T), bool), "mem_mask": np.zeros((B, T), bool),
        "q_issue": f64((B, Q)), "q_about": f64((B, Q)), "q_mask": np.zeros((B, Q), bool),
        "q_lead": np.zeros((B, Q), np.int64), "q_fc": np.zeros((B, Q, S), np.float32),
        "q_fc_mask": np.zeros((B, Q, S), bool),
        "err": np.zeros((B, R, S, Lc), np.float32), "err_mask": np.zeros((B, R, S, Lc), bool),
        "err_row": np.zeros((B, R), np.int64), "err_rmask": np.zeros((B, R), bool),
        "z": np.zeros((B, Q, M), np.float32), "zmask": np.zeros((B, Q, M), bool),
        "codes": np.zeros((B * S + 1, CODE_DIM), np.float32),  # the last row is the zero code of "no source"
    }
    has_corr = any("err_corr" in p for p in passes)  # NaN for a pass without it
    if has_corr:
        out["err_corr"] = np.full((B, S, S, Lc), np.nan, np.float32)
    has_qcorr = any("q_err_corr" in p for p in passes)  # Task 14 fix round 1: the target per question
    if has_qcorr:
        out["q_err_corr"] = np.full((B, Q, S, S), np.nan, np.float32)
    groups = {"mem": [], "q": []}
    for b, p in enumerate(passes):
        t, q, s, r = len(p["t_issue"]), len(p["q_issue"]), int(p["n_src"]), len(p["err_row"])
        out["mem_t_issue"][b, :t] = p["t_issue"]
        out["mem_t_about"][b, :t] = p["t_about"]
        out["mem_t_issue"][b, t:] = p["t_end"]
        out["mem_t_about"][b, t:] = p["t_end"]
        out["mem_kind"][b, :t] = p["tier"]
        out["mem_tail"][b, :t] = p["is_tail"]
        out["mem_mask"][b, :t] = True
        out["q_issue"][b, :q] = p["q_issue"]
        out["q_about"][b, :q] = p["q_about"]
        out["q_issue"][b, q:] = p["t_end"]
        out["q_about"][b, q:] = p["t_end"]
        out["q_mask"][b, :q] = True
        out["q_lead"][b, :q] = p["q_lead"]
        fc = np.asarray(p["q_fc"], np.float32)
        out["q_fc_mask"][b, :q, :s] = np.isfinite(fc)
        out["q_fc"][b, :q, :s] = np.nan_to_num(fc)
        e = np.asarray(p["err"], np.float32)
        out["err_mask"][b, :r, :s, :e.shape[2]] = np.isfinite(e)
        out["err"][b, :r, :s, :e.shape[2]] = np.nan_to_num(e)
        out["err_row"][b, :r] = p["err_row"]
        out["err_rmask"][b, :r] = True
        zz = p["z"]
        out["z"][b, :q, :zz.shape[1]] = np.nan_to_num(zz)
        out["zmask"][b, :q, :zz.shape[1]] = p["zmask"] & np.isfinite(zz)
        codes = p["codes"] if "codes" in p else draw_codes(p.get("code_seed", 0), s)
        out["codes"][b * S:b * S + s] = codes
        if has_corr and "err_corr" in p:
            ec = p["err_corr"]
            out["err_corr"][b, :s, :s, :ec.shape[2]] = ec
        if has_qcorr and "q_err_corr" in p:
            out["q_err_corr"][b, :q, :s, :s] = p["q_err_corr"]
        for g, own, n, cl, sr, tg, base in (("mem", p["owner"], t, p["claim"], p["src"], None, b * T),
                                            ("q", p["q_owner"], q, p["q_claim"], p["q_src"], p["q_target"], b * Q)):
            cnt, rank = _buckets(own, n)
            code = np.where(sr >= 0, b * S + sr, B * S)
            groups[g].append((base + np.arange(n), cnt, base + own, rank, cl, code, sr,
                              tg if tg is not None else np.zeros(len(own), bool)))
    for g, lst in groups.items():
        slots = np.concatenate([x[0] for x in lst])
        cnt = np.concatenate([x[1] for x in lst])
        cslot = np.concatenate([x[2] for x in lst])
        rank = np.concatenate([x[3] for x in lst])
        cl = None if flat else np.concatenate([x[4] for x in lst]).astype(np.float32)
        code = np.concatenate([x[5] for x in lst])
        sr = np.concatenate([x[6] for x in lst])
        tg = np.concatenate([x[7] for x in lst])
        size = np.maximum(MIN_BUCKET, 2 ** np.ceil(np.log2(np.maximum(cnt, 1))).astype(np.int64))
        pos = np.full(int(slots.max()) + 1 if len(slots) else 0, -1, np.int64)
        bks = []
        ac_parts = []
        for K in np.unique(size):
            sel_m = size == K
            sel = slots[sel_m]
            pos[sel] = np.arange(len(sel))
            cm = size[np.searchsorted(slots, cslot)] == K if len(slots) else np.zeros(0, bool)
            i, k = pos[cslot[cm]], rank[cm]
            if flat:
                c_bk = cnt[sel_m]
                ac_parts.append(c_bk[c_bk > 0])
                bks.append({"slot": sel, "K": int(K), "i": i, "k": k, "rows": np.flatnonzero(cm),
                            "code_v": code[cm], "src_v": sr[cm], "tgt_v": tg[cm]})
                continue
            x = np.zeros((len(sel), K, Fd), np.float32)
            x[i, k] = cl[cm]
            msk = np.zeros((len(sel), K), bool)
            msk[i, k] = True
            cd = np.full((len(sel), K), B * S, np.int64)
            cd[i, k] = code[cm]
            ss = np.full((len(sel), K), -1, np.int64)
            ss[i, k] = sr[cm]
            tt = np.zeros((len(sel), K), bool)
            tt[i, k] = tg[cm]
            bks.append({"slot": sel, "x": x, "mask": msk, "code": cd, "src": ss, "target": tt})
        out[g + "_buckets"] = bks
        if flat:
            ac = np.concatenate(ac_parts) if ac_parts else np.zeros(0, np.int64)
            out[g + "_active_cnt"] = ac
            out[g + "_minmax"] = np.array([int(ac.min()) if len(ac) else 0, int(ac.max()) if len(ac) else 0], np.int64)
    if flat:
        out["claim_fields"] = int(Fd)
        out["n_codes"] = int(B * S)  # the "no source" code
    return out


def materialize(b, claims, device=None, flat_only=False):
    """A flat collate_np batch (numpy or tensors) and the passes' claims {"mem": [claim of each pass], "q": [q_claim
    of each pass]} (arrays or tensors, in pass order) -> collate()'s batch on `device`: the padded buckets are made
    there by scatter. With flat_only=True (EventPFN-V2), builds zero-padding mem_flat/q_flat directly on `device`
    without 3D padded bucket allocations or GPU->CPU syncs."""
    def dev_t(v):
        t = torch.from_numpy(v) if isinstance(v, np.ndarray) else v
        return t.to(device) if device is not None else t

    Fd, none_code = int(b["claim_fields"]), int(b["n_codes"])
    skip_suf = ("_buckets", "_active_cnt", "_minmax")
    out = {k: dev_t(v) for k, v in b.items()
           if not k.endswith(skip_suf) and k not in ("claim_fields", "n_codes")}
    for g in ("mem", "q"):
        parts = [dev_t(a) for a in claims[g]]
        cl = torch.cat(parts).float() if parts else torch.zeros((0, Fd), device=device)
        dv = cl.device
        if flat_only:
            xs, cds, srcs, tgts, owns = [], [], [], [], []
            for bk in b[g + "_buckets"]:
                slot = dev_t(bk["slot"])
                K = int(bk["K"])
                i, k, rows = dev_t(bk["i"]), dev_t(bk["k"]), dev_t(bk["rows"])
                if len(rows):
                    order = torch.argsort(i * K + k)
                    xs.append(cl[rows[order]])
                    cds.append(dev_t(bk["code_v"])[order])
                    srcs.append(dev_t(bk["src_v"])[order])
                    tgts.append(dev_t(bk["tgt_v"])[order])
                    owns.append(slot[i[order]])
            if xs:
                fx = torch.cat(xs, 0)
                fcd = torch.cat(cds, 0)
                fsrc = torch.cat(srcs, 0)
                ftgt = torch.cat(tgts, 0)
                fown = torch.cat(owns, 0)
            else:
                fx = torch.zeros((0, Fd), dtype=torch.float32, device=dv)
                fcd = torch.zeros((0,), dtype=torch.int64, device=dv)
                fsrc = torch.zeros((0,), dtype=torch.int64, device=dv)
                ftgt = torch.zeros((0,), dtype=torch.bool, device=dv)
                fown = torch.zeros((0,), dtype=torch.int64, device=dv)
            ac_raw = b.get(g + "_active_cnt")
            mm_raw = b.get(g + "_minmax")
            ac = dev_t(ac_raw) if ac_raw is not None else torch.zeros((0,), dtype=torch.int64, device=dv)
            if mm_raw is not None:
                min_l, max_l = int(mm_raw[0]), int(mm_raw[1])
            else:
                min_l, max_l = (int(ac.min()), int(ac.max())) if len(ac) else (0, 0)
            out[g + "_flat"] = {
                "x": fx, "code": fcd, "src": fsrc, "target": ftgt, "owner": fown,
                "active_cnt": ac, "min_l": min_l, "max_l": max_l,
            }
            continue
        bks = []
        for bk in b[g + "_buckets"]:
            n, K = len(bk["slot"]), int(bk["K"])
            i, k, rows = dev_t(bk["i"]), dev_t(bk["k"]), dev_t(bk["rows"])
            x = torch.zeros((n, K, Fd), dtype=torch.float32, device=dv)
            msk = torch.zeros((n, K), dtype=torch.bool, device=dv)
            cd = torch.full((n, K), none_code, dtype=torch.int64, device=dv)
            ss = torch.full((n, K), -1, dtype=torch.int64, device=dv)
            tt = torch.zeros((n, K), dtype=torch.bool, device=dv)
            if len(rows):
                x[i, k] = cl[rows]
                msk[i, k] = True
                cd[i, k] = dev_t(bk["code_v"])
                ss[i, k] = dev_t(bk["src_v"])
                tt[i, k] = dev_t(bk["tgt_v"])
            bks.append({"slot": dev_t(bk["slot"]), "x": x, "mask": msk, "code": cd, "src": ss, "target": tt})
        out[g + "_buckets"] = bks
    return out


def to_torch(batch, device=None):
    def conv(v):
        if isinstance(v, np.ndarray):
            v = torch.from_numpy(v)
        if isinstance(v, torch.Tensor):
            return v.to(device) if device is not None else v
        if isinstance(v, list):
            return [{k: conv(x) for k, x in d.items()} for d in v]
        return v
    return {k: conv(v) for k, v in batch.items()}


# ================================================================ the input and target guard (spec 5.7)

def _memory_names():
    """(IDX, FLAG_FIELDS) of Task 23's memory module, or ({}, ()) without it."""
    try:
        import importlib
        mm = importlib.import_module("eventpfn.memory")
        return dict(mm.IDX), tuple(mm.FLAG_FIELDS)
    except Exception:
        return {}, ()


def guard_bounds(clamp, edges, fields=None):
    """Bounds of the trainer's guard, applied to every batch before the forward (spec 5.7: continuous inputs clamped
    to the prior's 0.5-99.5% range in training and scoring alike, flags exempt; targets clamped to the outer bin
    borders, so a target beyond them falls in the outer bar).

    clamp: None, an array (2, F) of lower and upper bounds per claim field (nan: no bound) or a dict {field: (lo, hi)}
    -- the table Task 22 freezes (results/eventpfn/clamp_v9.npy; until then clamp_v9_provisional.npy), the one
    memory.build applies to claims. edges: the bin borders (None: no bound on z, and none for q_fc and err where the
    table has none). Returns float32 arrays: claim (2, F), -inf / inf where
    unbounded and for flag fields; z (2,) the outer borders; fc and err (2,) for q_fc and err, which are in the frame's
    units: the table's loc and err columns where bounded, else the outer borders."""
    F = int(fields or CLAIM_FIELDS)
    idx, flags = _memory_names()
    B = np.full((2, F), np.nan)
    if isinstance(clamp, dict):
        for k, (lo, hi) in clamp.items():
            B[:, idx[k]] = (lo, hi)
    elif clamp is not None:
        B = np.asarray(clamp, float).copy()
        assert B.shape == (2, F), f"clamp table {B.shape}, claims have {F} fields"
    for n in flags:
        if idx.get(n, F) < F:
            B[:, idx[n]] = np.nan
    zb = np.array([-np.inf, np.inf]) if edges is None else np.array([float(edges[0]), float(edges[-1])])

    def col(name):
        j = idx.get(name)
        if clamp is None or j is None or j >= F or not np.isfinite(B[:, j]).all():
            return zb.copy()
        return B[:, j].copy()

    claim = np.stack([np.where(np.isfinite(B[0]), B[0], -np.inf), np.where(np.isfinite(B[1]), B[1], np.inf)])
    return {"claim": claim.astype(np.float32), "z": zb.astype(np.float32), "fc": col("loc").astype(np.float32),
            "err": col("err").astype(np.float32)}


_GUARD_CACHE = {}


def _cached_guard_bounds(bounds, dev):
    key = (id(bounds), str(dev))
    entry = _GUARD_CACHE.get(key)
    if entry is not None:
        refs, tensors = entry
        if all(bounds[k] is refs[k] for k in ("claim", "z", "fc", "err")):
            return tensors
    if len(_GUARD_CACHE) >= 32:
        _GUARD_CACHE.clear()
    tensors = {k: torch.as_tensor(v, device=dev) for k, v in bounds.items()}
    _GUARD_CACHE[key] = ({k: bounds[k] for k in ("claim", "z", "fc", "err")}, tensors)
    return tensors


def guard(b, bounds, targets=True):
    """Clamps a collated batch (tensors, any device) in place with guard_bounds' bounds: every claim of every bucket
    per field, q_fc, err and (targets=True, training) the targets z. Scoring calls it with targets=False: the inputs
    are clamped as in training (spec 5.7), a score is on the real target. NaN stays NaN (the trainer fails loudly on
    a non-finite loss). Returns the number of valid targets that were moved (a tensor on the batch's device)."""
    dev = b["z"].device
    t = _cached_guard_bounds(bounds, dev)
    for g in ("mem_buckets", "q_buckets"):
        if g in b:
            for bk in b[g]:
                bk["x"] = torch.clamp(bk["x"], t["claim"][0], t["claim"][1])
    for g in ("mem_flat", "q_flat"):
        if g in b:
            b[g]["x"] = torch.clamp(b[g]["x"], t["claim"][0], t["claim"][1])
    moved = torch.zeros((), dtype=torch.long, device=dev)
    if targets:
        z0 = b["z"]
        b["z"] = torch.clamp(z0, t["z"][0], t["z"][1])
        moved = ((b["z"] != z0) & b["zmask"]).sum()
    b["q_fc"] = torch.clamp(b["q_fc"], t["fc"][0], t["fc"][1])
    b["err"] = torch.clamp(b["err"], t["err"][0], t["err"][1])
    return moved


# ================================================================ rotary encoding on two time coordinates

_ROPE_FREQ_CACHE = {}


def _rope_freqs(n, lo_min, hi_days, device=None):
    """n angular frequencies (radians per day), periods log-spaced from lo_min minutes to hi_days days (cached)."""
    dev_key = str(device) if device is not None else "cpu"
    key = (int(n), float(lo_min), float(hi_days), dev_key)
    cached = _ROPE_FREQ_CACHE.get(key)
    if cached is not None:
        return cached
    periods = np.geomspace(lo_min / 1440.0, hi_days, n) if n > 1 else np.array([lo_min / 1440.0])
    f = torch.tensor(2 * np.pi / periods, dtype=torch.float64, device=device)
    _ROPE_FREQ_CACHE[key] = f
    return f


def rope_angles(t_issue, t_about, dh, rope_min_minutes=1.0, rope_max_days=365.0, two=True):
    """Angles (B, 1, N, dh/2) in float64 from times already relative to the window end (float64, days)."""
    assert dh % 4 == 0, dh
    planes = dh // 2
    with torch.autocast(t_issue.device.type, enabled=False):
        if two:
            f = _rope_freqs(planes // 2, rope_min_minutes, rope_max_days, device=t_issue.device)
            ang = torch.cat([t_issue.double()[..., None] * f, t_about.double()[..., None] * f], -1)
        else:
            f = _rope_freqs(planes, rope_min_minutes, rope_max_days, device=t_issue.device)
            ang = t_issue.double()[..., None] * f
    return ang[:, None]


def _apply_rope(x, cos, sin):
    """x (B, H, N, dh); planes are (x[j], x[j + dh/2]); rotation done in float32."""
    with torch.autocast(x.device.type, enabled=False):
        xf = x.float()
        h = xf.shape[-1] // 2
        a, b = xf[..., :h], xf[..., h:]
        out = torch.cat([a * cos - b * sin, a * sin + b * cos], -1)
    return out.to(x.dtype)


def rope2(x, t_issue, t_about, rope_min_minutes=1.0, rope_max_days=365.0, two=True):
    """Two-coordinate rotary encoding (spec 5.6): half of each head's planes rotated by t_issue, half by t_about
    (all by t_issue when two=False). x (B, H, N, dh); times (B, N) relative to the window end, in days."""
    ang = rope_angles(t_issue, t_about, x.shape[-1], rope_min_minutes, rope_max_days, two)
    return _apply_rope(x, torch.cos(ang).float(), torch.sin(ang).float())


# ================================================================ guarded Cholesky

def chol_guarded(A, unit, tries=6):
    """Cholesky of a batch of matrices, each on its own: a matrix that fails gets jitter unit * 1e-4 * 10^k added
    (k = 1..tries, raised only for that matrix); one still failing after the last try is replaced by the identity, so
    L is always valid. unit: per-matrix scale broadcastable to A.shape[:-2]. Returns L, ok (A.shape[:-2] bool,
    False where the identity was used), number of matrices that needed a retry, number that failed."""
    n = A.shape[-1]
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    L, info = torch.linalg.cholesky_ex(A)
    bad = info > 0
    n_retry = bad.sum()
    if bool(n_retry):
        unit = torch.as_tensor(unit, device=A.device, dtype=A.dtype).expand(A.shape[:-2])
        extra = torch.zeros(A.shape[:-2], device=A.device, dtype=A.dtype)
        for k in range(1, tries + 1):
            extra = torch.where(bad, unit * JITTER * 10.0 ** k, extra)
            L, info = torch.linalg.cholesky_ex(A + extra[..., None, None] * eye)
            bad = info > 0
            if not bool(bad.any()):
                break
        if bool(bad.any()):
            A2 = torch.where(bad[..., None, None], eye.expand_as(A), A + extra[..., None, None] * eye)
            L, _ = torch.linalg.cholesky_ex(A2)
    return L, ~bad, n_retry, bad.sum()


# ================================================================ evidence attention (5.2a)

class EvidenceAttention(nn.Module):
    """Attention of queries xq (N, Lq, d) over keys xk (N, K, d) with a key mask (N, K).

    mode "softmax": plain multi-head softmax (used where cfg["evidence"] is "off"). "null": softmax with a learned
    null key (value zero). "ridge" / "diag" / "full" ("cov" maps to "full" here): a share `softmax_share` of the heads
    stay softmax, the rest solve. Solve heads: one shared projection gives normalised relevance vectors r; relevance
    kernel temp * r_i . r_j; system A = temp R_k R_k^T [+ noise kernel n_i . n_j, normalised second projection, "full"]
    + diag (one learned constant per head "ridge"; a learned per-key softplus "diag"/"full") + JITTER I, solved by
    Cholesky in float32 outside autocast against the query's relevance vector. Output: learned default plus the
    weighted sum of the values' differences from it; posterior variance temp - k_q^T w per head, passed with the
    output into the output projection and returned.
    `fixed_diag` (float or None) overrides the learned diagonal / ridge constant (tests). A system whose Cholesky
    fails gets more jitter on its own (chol_guarded); one that still fails reads nothing (output = default); both are
    counted in the buffers n_retry and n_fail."""

    def __init__(s, d, heads, mode="softmax", softmax_share=0.0):
        super().__init__()
        mode = "full" if mode == "cov" else mode
        assert mode in ("softmax", "null", "ridge", "diag", "full"), mode
        assert d % heads == 0
        s.d, s.H, s.dh, s.mode = d, heads, d // heads, mode
        s.Hm = heads if mode in ("softmax", "null") else int(round(softmax_share * heads))
        s.Hs = heads - s.Hm
        dh = s.dh
        s.fixed_diag = None
        s.wv = nn.Linear(d, heads * dh)
        if s.Hm:
            s.wq = nn.Linear(d, s.Hm * dh)
            s.wk = nn.Linear(d, s.Hm * dh)
            if mode == "null":
                s.null_k = nn.Parameter(torch.randn(s.Hm, dh) * 0.02)
        if s.Hs:
            s.wr = nn.Linear(d, s.Hs * dh)
            s.log_temp = nn.Parameter(torch.zeros(s.Hs))
            s.default = nn.Parameter(torch.zeros(s.Hs, dh))
            if mode == "ridge":
                s.ridge = nn.Parameter(torch.full((s.Hs,), -2.0))
            else:
                s.wd = nn.Linear(d, s.Hs)
                nn.init.zeros_(s.wd.weight)
                nn.init.constant_(s.wd.bias, -2.0)
            if mode == "full":
                s.wn = nn.Linear(d, s.Hs * dh)
        s.wo = nn.Linear(heads * dh + s.Hs, d)
        s.register_buffer("n_retry", torch.zeros((), dtype=torch.long), persistent=False)  # Cholesky diagnostics
        s.register_buffer("n_fail", torch.zeros((), dtype=torch.long), persistent=False)

    def noise_features(s, xk):
        """Normalised noise projections (N, K, Hs, dh) and per-key diagonal (N, K, Hs), "full" mode only."""
        with torch.autocast(xk.device.type, enabled=False):
            N, K, _ = xk.shape
            n = F.normalize(s.wn(xk.float()).view(N, K, s.Hs, s.dh), dim=-1)
            dg = F.softplus(s.wd(xk.float()))
            if s.fixed_diag is not None:
                dg = torch.full_like(dg, float(s.fixed_diag))
        return n, dg

    def _softmax(s, xq, xk, v, mask):
        N, Lq, _ = xq.shape
        K = xk.shape[1]
        q = s.wq(xq).view(N, Lq, s.Hm, s.dh).transpose(1, 2)
        k = s.wk(xk).view(N, K, s.Hm, s.dh).transpose(1, 2)
        vm = v[:, :, :s.Hm].transpose(1, 2)
        m = mask
        if s.mode == "null":
            k = torch.cat([s.null_k.to(k.dtype)[None, :, None, :].expand(N, -1, 1, -1), k], 2)
            vm = torch.cat([vm.new_zeros(N, s.Hm, 1, s.dh), vm], 2)
            m = torch.cat([mask.new_ones(N, 1), mask], 1)
        anyk = m.any(1)
        m = m | ~anyk[:, None]
        o = F.scaled_dot_product_attention(q, k, vm, attn_mask=m[:, None, None, :])
        return o * anyk[:, None, None, None].to(o.dtype)  # (N, Hm, Lq, dh)

    def _solve(s, xq, xk, v, mask):
        with torch.autocast(xq.device.type, enabled=False):
            N, Lq, _ = xq.shape
            K = xk.shape[1]
            xq, xk = xq.float(), xk.float()
            rk = F.normalize(s.wr(xk).view(N, K, s.Hs, s.dh), dim=-1).transpose(1, 2)  # (N, Hs, K, dh)
            rq = F.normalize(s.wr(xq).view(N, Lq, s.Hs, s.dh), dim=-1).transpose(1, 2)
            temp = torch.exp(s.log_temp)[None, :, None, None]
            A = temp * rk @ rk.transpose(-1, -2)
            rhs = temp * rk @ rq.transpose(-1, -2)  # (N, Hs, K, Lq)
            if s.mode == "ridge":
                dg = F.softplus(s.ridge)[None, :, None].expand(N, -1, K)
                if s.fixed_diag is not None:
                    dg = torch.full_like(dg, float(s.fixed_diag))
            else:
                if s.mode == "full":
                    n, dgk = s.noise_features(xk)
                    n = n.transpose(1, 2)
                    A = A + n @ n.transpose(-1, -2)
                else:
                    dgk = F.softplus(s.wd(xk))
                    if s.fixed_diag is not None:
                        dgk = torch.full_like(dgk, float(s.fixed_diag))
                dg = dgk.transpose(1, 2)  # (N, Hs, K)
            A = A + torch.diag_embed(dg + JITTER)
            km = mask[:, None, :].float()
            pair = km[..., :, None] * km[..., None, :]
            eye = torch.eye(K, device=A.device, dtype=A.dtype)
            A = A * pair + eye * (1 - pair)
            rhs = rhs * km[..., None]
            L, ok, n_retry, n_fail = chol_guarded(A, 1.0)
            with torch.no_grad():
                s.n_retry += n_retry
                s.n_fail += n_fail
            w = torch.cholesky_solve(rhs, L) * ok[..., None, None]  # (N, Hs, K, Lq); a failed system reads nothing
            vs = v[:, :, s.Hm:].float().transpose(1, 2)  # (N, Hs, K, dh)
            dflt = s.default[None, :, None, :]
            o = dflt + w.transpose(-1, -2) @ (vs - dflt)  # (N, Hs, Lq, dh)
            var = temp[..., 0] - (rhs * w).sum(-2)  # (N, Hs, Lq), unclamped
        return o, var

    def forward(s, xq, xk, mask, return_heads=False):
        N, Lq, _ = xq.shape
        v = s.wv(xk).view(N, xk.shape[1], s.H, s.dh)
        parts, var = [], None
        if s.Hm:
            parts.append(s._softmax(xq, xk, v, mask))
        if s.Hs:
            o, var = s._solve(xq, xk, v, mask)
            var = var.clamp(min=0.0)  # a guard against float error; the formula is >= 0 (tested on _solve)
            parts.append(o.to(v.dtype))
        heads = torch.cat(parts, 1)  # (N, H, Lq, dh)
        flat = heads.transpose(1, 2).reshape(N, Lq, s.H * s.dh)
        if s.Hs:
            flat = torch.cat([flat, var.transpose(1, 2).to(flat.dtype)], -1)
        out = s.wo(flat)
        if return_heads:
            return out, var, heads
        return out, var


# ================================================================ error covariance measured in context (5.2a)

class ErrorCovariance(nn.Module):
    """For each question: one softmax head over the native row tokens visible at its issue time gives row weights;
    the weighted second moment of the sources' outcome errors at the question's lead class, over rows where both
    sources of a pair have an outcome, is shrunk toward the feature-based kernel (correlation scaled by the measured
    sds) by lambda = n_eff / (n_eff + kappa), kappa learned (log_kappa = -inf means no shrinkage); solved against
    ones over the sources with a target forecast: weights w = S^-1 1 / 1'S^-1 1, variance 1 / 1'S^-1 1.
    Each question's matrix gets its own jitter (chol_guarded); one that still fails falls back to inverse-variance
    weights from its diagonal (counted in n_fail), so no question's solve depends on another's."""

    def __init__(s, d, dk=64):
        super().__init__()
        s.dk = dk
        s.wq = nn.Linear(d, dk)
        s.wk = nn.Linear(d, dk)
        s.log_kappa = nn.Parameter(torch.tensor(math.log(8.0)))
        s.feat = nn.Linear(4, d)
        s.register_buffer("n_retry", torch.zeros((), dtype=torch.long), persistent=False)
        s.register_buffer("n_fail", torch.zeros((), dtype=torch.long), persistent=False)

    def row_weights(s, qv, rowv, row_t, q_t, row_mask):
        sc = (s.wq(qv).float() @ s.wk(rowv).float().transpose(-1, -2)) / math.sqrt(s.dk)  # (B, Q, R)
        vis = row_mask[:, None, :] & (row_t[:, None, :] <= q_t[:, :, None])
        sc = sc.masked_fill(~vis, float("-inf"))
        anyv = vis.any(-1, keepdim=True)
        w = torch.softmax(sc.masked_fill(~anyv, 0.0), -1)
        return w * anyv

    def forward(s, qv, rowv, row_t, q_t, row_mask, err, err_mask, q_lead, Kf, fc, fc_mask):
        with torch.autocast(qv.device.type, enabled=False):
            B, Q, S = fc.shape
            om = s.row_weights(qv, rowv, row_t, q_t, row_mask)  # (B, Q, R)
            bi = torch.arange(B, device=qv.device)[:, None]
            e = err.permute(0, 3, 1, 2)[bi, q_lead].float()  # (B, Q, R, S)
            m = err_mask.permute(0, 3, 1, 2)[bi, q_lead].float()
            e = e * m
            Nst = torch.einsum("bqr,bqrs,bqrt->bqst", om, m, m)
            Sq = torch.einsum("bqr,bqrs,bqrt->bqst", om * om, m, m)
            Mst = torch.einsum("bqr,bqrs,bqrt->bqst", om, e, e)
            has = Nst > 1e-12
            C = Mst / Nst.clamp(min=1e-12)
            neff = torch.where(has, Nst ** 2 / Sq.clamp(min=1e-20), torch.zeros_like(Nst))
            dvar = torch.diagonal(C, dim1=-2, dim2=-1)
            dhas = torch.diagonal(has, dim1=-2, dim2=-1)
            sd = torch.where(dhas, dvar.clamp(min=1e-12).sqrt(), torch.ones_like(dvar))
            target = Kf.float() * sd[..., :, None] * sd[..., None, :]
            kappa = torch.exp(s.log_kappa)
            lam = torch.where(has, neff / (neff + kappa).clamp(min=1e-12), torch.zeros_like(neff))
            Sig = lam * C + (1 - lam) * target
            a = fc_mask.float()
            pair = a[..., :, None] * a[..., None, :]
            eye = torch.eye(S, device=qv.device)
            scale = (torch.diagonal(Sig, dim1=-2, dim2=-1) * a).sum(-1) / a.sum(-1).clamp(min=1)
            scale = scale.clamp(min=1e-8)[..., None, None]
            Sig = Sig * pair + eye * scale * (1 - pair)
            L, ok, n_retry, n_fail = chol_guarded(Sig + eye * scale * JITTER, scale[..., 0, 0])
            with torch.no_grad():
                s.n_retry += n_retry
                s.n_fail += n_fail
            x = torch.cholesky_solve(a[..., None], L)[..., 0] * a  # (B, Q, S)
            xd = a / torch.diagonal(Sig, dim1=-2, dim2=-1).clamp(min=1e-12)  # fallback: inverse-variance weights
            x = torch.where(ok[..., None], x, xd)
            tot = x.sum(-1)
            present = a.sum(-1) > 0
            tot = torch.where(present, tot, torch.ones_like(tot))
            w = x / tot[..., None]
            var = torch.where(present, 1.0 / tot.clamp(min=1e-12), torch.ones_like(tot))
            comb = (w * fc.float()).sum(-1)
            ne = (neff * pair).sum((-1, -2)) / pair.sum((-1, -2)).clamp(min=1)
            f = torch.stack([comb, torch.log(var.clamp(min=1e-8)) * present, torch.log1p(ne), present.float()], -1)
        return {"w": w, "var": var, "comb": comb, "neff": ne, "present": present, "ok": ok,
                "feat": s.feat(f.to(qv.dtype))}


# ================================================================ claim pool (5.2)

class _MLP(nn.Sequential):
    def __init__(s, d, mult=4):
        super().__init__(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))


class ClaimLayer(nn.Module):
    def __init__(s, d, heads, mode, share):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.att = EvidenceAttention(d, heads, mode, share)
        s.mlp = _MLP(d)

    def forward(s, h, mask):
        x = s.ln1(h)
        h = h + s.att(x, x, mask)[0]
        return h + s.mlp(s.ln2(h))


class ClaimPool(nn.Module):
    """Claim MLP to width claim_d (claim fields with the source code concatenated), claim_layers softmax attention
    layers over each token's claims, a learned pooling query, a projection to d. Permutation invariant within a token.
    The pooling query is the one place inside a token where EvidenceAttention replaces softmax (spec 5.2a "Where")."""

    def __init__(s, fields, cfg):
        super().__init__()
        cd = cfg["claim_d"]
        hc = max(2, cd // 32)
        mode = {"off": "softmax", "cov": "full"}.get(cfg["evidence"], cfg["evidence"])
        share = cfg.get("evidence_softmax", 0.0)
        s.inp = nn.Sequential(nn.Linear(fields + CODE_DIM, cd), nn.GELU(), nn.Linear(cd, cd))
        s.layers = nn.ModuleList([ClaimLayer(cd, hc, "softmax", 0.0) for _ in range(cfg["claim_layers"])])
        s.ln = nn.LayerNorm(cd)
        s.query = nn.Parameter(torch.randn(1, 1, cd) * 0.02)
        s.pool = EvidenceAttention(cd, hc, mode, share)
        s.proj = nn.Sequential(nn.LayerNorm(cd), nn.Linear(cd, cfg["d"]))

    def forward(s, x, code, mask):
        h = s.inp(torch.cat([x, code], -1))
        for lay in s.layers:
            h = lay(h, mask)
        h = s.ln(h)
        p, _ = s.pool(s.query.expand(h.shape[0], -1, -1).to(h.dtype), h, mask)
        return s.proj(p[:, 0]), h


# ================================================================ body

# The body's attention: "sdpa" (scaled_dot_product_attention with the dense (B, 1, N, N) mask of attention_mask) or
# "flex" (FlexAttention with a block mask built from the same rule, the token axis padded to a multiple of FLEX_PAD
# with tokens that see only themselves, so only the blocks with any allowed pair are computed; the trainer sets it,
# EVENTPFN9_ATTN). Real tokens' outputs are the same function either way.
ATTN_IMPL = "sdpa"
FLEX_PAD = 128
_FLEX_BUCKETS = (512, 1024, 1536, 1792, 1920)
_FLEX = {}


def _has_triton():
    if "triton" not in _FLEX:
        import importlib.util
        _FLEX["triton"] = importlib.util.find_spec("triton") is not None
    return _FLEX["triton"]


def _flex_pad_len(N):
    for b in _FLEX_BUCKETS:
        if N <= b:
            return b
    return -(-N // FLEX_PAD) * FLEX_PAD


def _flex_fn():
    if "f" not in _FLEX:
        from torch.nn.attention.flex_attention import flex_attention
        _FLEX["f"] = torch.compile(flex_attention, dynamic=True) if _has_triton() else flex_attention
    return _FLEX["f"]


def _f64_to_ord_i64(t):
    """Sync-free IEEE-754 order-preserving bijection float64 -> int64 (canonicalizing -0.0 -> +0.0)."""
    bits = (t.double() + 0.0).view(torch.int64)
    return torch.where(bits < 0, bits ^ 0x7fffffffffffffff, bits)


def flex_block_mask(b, n_pad):
    """attention_mask(b)'s rule as a FlexAttention block mask over n_pad tokens ([memory; questions; padding])."""
    from torch.nn.attention.flex_attention import create_block_mask
    B = b["mem_t_issue"].shape[0]
    return create_block_mask(flex_mask_mod(b, n_pad), B, None, n_pad, n_pad, device=b["mem_t_issue"].device,
                             _compile=_has_triton())


def flex_mask_mod(b, n_pad):
    """The mask_mod of flex_block_mask: (batch, head, query, key) index tensors -> may attend (attention_mask's rule;
    a padding token sees only itself)."""
    ti, tail, valid, qi = b["mem_t_issue"], b["mem_tail"], b["mem_mask"], b["q_issue"]
    B, T = ti.shape
    Q = qi.shape[1]
    extra = n_pad - T - Q
    z = lambda n, v=False: torch.full((B, n), v, dtype=torch.bool, device=ti.device)  # noqa: E731
    t = torch.cat([ti, qi, torch.zeros(B, extra, dtype=ti.dtype, device=ti.device)], 1)
    t = _f64_to_ord_i64(t)  # sync-free exact IEEE-754 order-preserving int64 compares
    is_mem = torch.cat([z(T, True), z(Q + extra)], 1)
    is_q = torch.cat([z(T), z(Q, True), z(extra)], 1)
    pre = torch.cat([~tail, z(Q + extra)], 1)
    tl = torch.cat([tail, z(Q + extra)], 1)
    vm = torch.cat([valid, z(Q + extra)], 1)

    def mm(bi, h, q, kv):
        tq, tk = t[bi, q], t[bi, kv]
        memrow = (pre[bi, q] & pre[bi, kv]) | (tl[bi, q] & (pre[bi, kv] | (tk <= tq)))
        qrow = is_q[bi, q] & (tk <= tq)
        return (q == kv) | (vm[bi, kv] & ((is_mem[bi, q] & memrow) | qrow))
    return mm


class Block(nn.Module):
    def __init__(s, d, heads):
        super().__init__()
        s.H, s.dh = heads, d // heads
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d)
        s.proj = nn.Linear(d, d)
        s.mlp = _MLP(d)

    def forward(s, x, mask, cos, sin):
        B, N, d = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, N, 3, s.H, s.dh).permute(2, 0, 3, 1, 4)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if isinstance(mask, torch.Tensor):
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:  # a FlexAttention block mask
            a = _flex_fn()(q, k, v, block_mask=mask)
        x = x + s.proj(a.transpose(1, 2).reshape(B, N, d))
        return x + s.mlp(s.ln2(x))


def attention_mask(b):
    """Spec 5.4 as a (B, 1, N, N) boolean mask over [memory tokens; questions] (True: may attend)."""
    ti, tail, valid = b["mem_t_issue"], b["mem_tail"], b["mem_mask"]
    qi, qm = b["q_issue"], b["q_mask"]
    B, T = ti.shape
    Q = qi.shape[1]
    pre = ~tail
    mm = (pre[:, :, None] & pre[:, None, :]) | (tail[:, :, None] & (pre[:, None, :] | (ti[:, None, :] <= ti[:, :, None])))
    mm = mm & valid[:, None, :]
    qmem = (ti[:, None, :] <= qi[:, :, None]) & valid[:, None, :]
    top = torch.cat([mm, mm.new_zeros(B, T, Q)], 2)
    bot = torch.cat([qmem, torch.eye(Q, dtype=torch.bool, device=ti.device).expand(B, Q, Q)], 2)
    m = torch.cat([top, bot], 1)
    eye = torch.eye(T + Q, dtype=torch.bool, device=ti.device)
    return (m | eye)[:, None]  # a pad token attends to itself only


# ================================================================ EventPFN-V2 modules

_ASINH_COLS = (
    "loc", "lo", "hi",
    "err", "err_level", "err_consensus",
    "stat_mean", "stat_median", "stat_last", "stat_mean_change", "stat_band_ratio",
    "size", "surprise",
)


def _swiglu_hidden(d, cfg_val=None):
    if cfg_val is not None:
        return int(cfg_val)
    return int(((d * 8 / 3) + 63) // 64 * 64)


def _grad_ckpt_mode(val):
    """Normalize grad_checkpoint setting -> 'off' | 'claimpool_only' | 'selective' | 'full'."""
    if isinstance(val, bool):
        return "full" if val else "off"
    s = str(val or "").strip().lower()
    if s in ("", "0", "false", "off", "none"):
        return "off"
    if s in ("claimpool_only", "claimpool", "pool", "pool_only"):
        return "claimpool_only"
    if s in ("selective", "sel", "ffn"):
        return "selective"
    if s in ("1", "true", "full", "on"):
        return "full"
    raise ValueError(f"unknown grad_checkpoint mode {val!r} (expected off|claimpool_only|selective|full)")


class RMSNorm(nn.Module):
    """Fused RMSNorm preserving autocast bf16 dtype (avoids PyTorch autocast upcasting RMSNorm to fp32)."""

    def __init__(s, d, eps=1e-6):
        super().__init__()
        s.d, s.eps = int(d), float(eps)
        s.weight = nn.Parameter(torch.ones(s.d))

    def forward(s, x):
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        xd = x if x.dtype == dt else x.to(dt)
        with torch.autocast(x.device.type, enabled=False):
            return F.rms_norm(xd, (s.d,), s.weight.to(dt), s.eps)


class SwiGLU(nn.Module):
    def __init__(s, d, hidden):
        super().__init__()
        s.w_gate = nn.Linear(d, hidden, bias=False)
        s.w_up = nn.Linear(d, hidden, bias=False)
        s.w_down = nn.Linear(hidden, d, bias=False)

    def forward(s, x):
        return s.w_down(F.silu(s.w_gate(x)) * s.w_up(x))


def _jagged_sdpa(q, k, v, offsets, min_l, max_l):
    """Self-attention over jagged sequences (C, H, dh) with offsets (N_active + 1,), min_l >= 1.
    Uses PyTorch Jagged NestedTensor SDPA; falls back cleanly to padded masked SDPA on CPU if unsupported."""
    try:
        nq = torch.nested.nested_tensor_from_jagged(q, offsets=offsets, min_seqlen=min_l, max_seqlen=max_l).transpose(1, 2)
        nk = torch.nested.nested_tensor_from_jagged(k, offsets=offsets, min_seqlen=min_l, max_seqlen=max_l).transpose(1, 2)
        nv = torch.nested.nested_tensor_from_jagged(v, offsets=offsets, min_seqlen=min_l, max_seqlen=max_l).transpose(1, 2)
        return F.scaled_dot_product_attention(nq, nk, nv).transpose(1, 2).values()
    except (RuntimeError, NotImplementedError):
        if q.is_cuda:
            raise
        C, H, dh = q.shape
        lens = offsets[1:] - offsets[:-1]
        B_seq = len(lens)
        dev, dt = q.device, q.dtype
        qp = torch.zeros(B_seq, max_l, H, dh, device=dev, dtype=dt)
        kp = torch.zeros(B_seq, max_l, H, dh, device=dev, dtype=dt)
        vp = torch.zeros(B_seq, max_l, H, dh, device=dev, dtype=dt)
        msk = torch.zeros(B_seq, max_l, device=dev, dtype=torch.bool)
        for i in range(B_seq):
            a, b_ = int(offsets[i]), int(offsets[i + 1])
            L_i = b_ - a
            qp[i, :L_i] = q[a:b_]
            kp[i, :L_i] = k[a:b_]
            vp[i, :L_i] = v[a:b_]
            msk[i, :L_i] = True
        o = F.scaled_dot_product_attention(
            qp.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2),
            attn_mask=msk[:, None, None, :],
        ).transpose(1, 2)
        return o[msk]


class ClaimLayerV2(nn.Module):
    """Flat jagged claim self-attention layer: RMSNorm + QK-Norm + split QKV/O + SwiGLU(int(cd*8/3))."""

    def __init__(s, cd, hc):
        super().__init__()
        assert cd % hc == 0
        s.cd, s.hc, s.dh = cd, hc, cd // hc
        s.norm1 = RMSNorm(cd, eps=1e-6)
        s.norm2 = RMSNorm(cd, eps=1e-6)
        s.wq = nn.Linear(cd, cd, bias=False)
        s.wk = nn.Linear(cd, cd, bias=False)
        s.wv = nn.Linear(cd, cd, bias=False)
        s.wo = nn.Linear(cd, cd, bias=False)
        s.q_norm = RMSNorm(s.dh, eps=1e-6)
        s.k_norm = RMSNorm(s.dh, eps=1e-6)
        s.ffn = SwiGLU(cd, max(32, int(cd * 8 / 3)))

    def _pre_attn(s, h):
        C = h.shape[0]
        xn = s.norm1(h)
        q = s.q_norm(s.wq(xn).view(C, s.hc, s.dh))
        k = s.k_norm(s.wk(xn).view(C, s.hc, s.dh))
        v = s.wv(xn).view(C, s.hc, s.dh)
        return q, k, v

    def _post_attn(s, h, o):
        h = h + s.wo(o)
        return h + s.ffn(s.norm2(h))

    def forward(s, h, offsets, min_l, max_l):
        C = h.shape[0]
        q, k, v = s._pre_attn(h)
        if C > 0:
            o = _jagged_sdpa(q, k, v, offsets, min_l, max_l).reshape(C, s.cd)
        else:
            o = (q + k + v).reshape(C, s.cd)
        return s._post_attn(h, o)


class ClaimPoolV2(nn.Module):
    """EventPFN-V2 jagged unpadded ClaimPool with Step 0 feature preprocessing (asinh + band width/skew),
    code RMSNorm(weight=0.25), target_emb, 2 jagged ClaimLayerV2 layers, and semantically partitioned learned
    queries with absent vectors concatenated to n_queries*cd -> RMSNorm -> Linear(n_queries*cd, d)."""

    def __init__(s, fields, cfg):
        super().__init__()
        s.fields = int(fields)
        cd = int(cfg["claim_d"])
        hc = max(2, cd // 32)
        s.cd, s.hc, s.dh = cd, hc, cd // hc
        s.d = int(cfg["d"])
        s.grad_checkpoint = _grad_ckpt_mode(cfg.get("grad_checkpoint", False)) in ("claimpool_only", "selective", "full")
        s.q_keys_query = bool(cfg.get("q_keys_query", False))
        s.use_text_arch = bool(cfg.get("use_text_arch", True))
        if s.use_text_arch:
            s.partition_names = ("numeric", "error_record", "text", "text_record") + (("keys",) if s.q_keys_query else ())
        else:
            s.partition_names = ("numeric_all", "error_record_all") + (("keys",) if s.q_keys_query else ())
        s.n_queries = len(s.partition_names)
        idx, _ = _memory_names()
        s.idx = idx
        s.asinh_idx = tuple(idx[c] for c in _ASINH_COLS if c in idx and idx[c] < s.fields)
        s.band_cols = all(c in idx and idx[c] < s.fields for c in ("loc", "lo", "hi", "has_loc", "has_band"))
        if s.band_cols:
            s._i_loc, s._i_lo, s._i_hi = idx["loc"], idx["lo"], idx["hi"]
            s._i_has_loc, s._i_has_band = idx["has_loc"], idx["has_band"]
        in_dim = s.fields + len(s.asinh_idx) + (2 if s.band_cols else 0)
        s.inp = nn.Sequential(nn.Linear(in_dim, cd), nn.SiLU(), nn.Linear(cd, cd))
        s.inp_norm = RMSNorm(cd, eps=1e-6)
        s.code_proj = nn.Linear(CODE_DIM, cd, bias=False)
        s.code_norm = RMSNorm(cd, eps=1e-6)
        nn.init.constant_(s.code_norm.weight, 0.25)
        s.target_emb = nn.Parameter(torch.randn(cd) * 0.02)
        s.layers = nn.ModuleList([ClaimLayerV2(cd, hc) for _ in range(int(cfg["claim_layers"]))])
        s.pool_norm = RMSNorm(cd, eps=1e-6)
        s.query = nn.Parameter(torch.randn(s.n_queries, cd) * 0.02)
        s.absent = nn.Parameter(torch.randn(s.n_queries, cd) * 0.02)
        s.pool_wq = nn.Linear(cd, cd, bias=False)
        s.pool_wk = nn.Linear(cd, cd, bias=False)
        s.pool_wv = nn.Linear(cd, cd, bias=False)
        s.pool_wo = nn.Linear(cd, cd, bias=False)
        s.pool_q_norm = RMSNorm(s.dh, eps=1e-6)
        s.pool_k_norm = RMSNorm(s.dh, eps=1e-6)
        s.proj_norm = RMSNorm(s.n_queries * cd, eps=1e-6)
        s.proj = nn.Linear(s.n_queries * cd, s.d, bias=False)

    def _preprocess(s, x, dt):
        with torch.autocast(x.device.type, enabled=False):
            xf = x.float()
            parts = [xf]
            if s.asinh_idx:
                parts.append(torch.asinh(torch.stack([xf[:, j] for j in s.asinh_idx], dim=-1)))
            if s.band_cols:
                loc = xf[:, s._i_loc]
                lo = xf[:, s._i_lo]
                hi = xf[:, s._i_hi]
                has_loc = (xf[:, s._i_has_loc] > 0.5).float()
                has_band = (xf[:, s._i_has_band] > 0.5).float()
                w_band = (hi - lo).clamp(min=0.0)
                band_width = torch.log1p(w_band) * has_band
                band_skew = ((hi + lo - 2.0 * loc) / (w_band + 1e-4)).clamp(-1.0, 1.0) * has_band * has_loc
                parts.append(band_width[:, None])
                parts.append(band_skew[:, None])
            out = torch.cat(parts, dim=-1) if len(parts) > 1 else xf
        return out.to(dt)

    def _flag(s, x, name):
        j = s.idx.get(name)
        if j is None or j >= s.fields:
            return torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
        return x[:, j] > 0.5

    def _partition_masks(s, x):
        t_truth = s._flag(x, "type_truth")
        t_fc = s._flag(x, "type_forecast")
        t_out = s._flag(x, "type_outcome")
        t_txt = s._flag(x, "type_text")
        t_cnt = s._flag(x, "type_count")
        t_rec = s._flag(x, "type_record")
        t_prof = s._flag(x, "type_profile")
        t_last = s._flag(x, "type_last")
        t_tgt = s._flag(x, "type_target")
        src_num = s._flag(x, "src_numeric")
        W = s._flag(x, "sel_while_stream") | s._flag(x, "sel_while_similar") | s._flag(x, "sel_while_any")
        m_num_all = t_truth | t_fc | t_last | t_tgt
        m_err = (t_out & src_num) | (t_rec & src_num & ~W) | t_prof
        m_txt = t_txt | t_cnt
        m_txt_rec = (t_out & ~src_num) | (t_rec & (W | ~src_num))
        if s.q_keys_query:
            other_qty = s._flag(x, "other_qty")
            m_num = m_num_all & ~other_qty
            m_keys = m_num_all & other_qty
        else:
            m_num = m_num_all
            m_keys = None
        if s.use_text_arch:
            parts = [m_num, m_err, m_txt, m_txt_rec]
        else:
            parts = [m_num | m_txt, m_err | m_txt_rec]
        if m_keys is not None:
            parts.append(m_keys)
        return torch.stack(parts, dim=-1)  # (C, n_queries)

    def _unpack_group(s, b, key, dev):
        fkey = key + "_flat"
        if fkey in b:
            fl = b[fkey]
            return (fl["x"], fl["code"], fl["src"], fl["target"], fl["owner"],
                    fl.get("cnt"), fl.get("active_cnt"), fl.get("min_l"), fl.get("max_l"))
        bks = b[key + "_buckets"]
        if not bks:
            z0 = torch.zeros((0,), device=dev, dtype=torch.long)
            return (torch.zeros((0, s.fields), device=dev, dtype=torch.float32),
                    z0, z0, torch.zeros((0,), device=dev, dtype=torch.bool),
                    z0, z0, None, None, None)
        xs, cds, srcs, tgts, owns, cnts = [], [], [], [], [], []
        for bk in bks:
            m = bk["mask"]
            cnts.append(m.sum(dim=1))
            r_idx, c_idx = m.nonzero(as_tuple=True)
            xs.append(bk["x"][r_idx, c_idx])
            cds.append(bk["code"][r_idx, c_idx])
            srcs.append(bk["src"][r_idx, c_idx])
            tgts.append(bk["target"][r_idx, c_idx])
            owns.append(bk["slot"][r_idx])
        return (torch.cat(xs, 0), torch.cat(cds, 0), torch.cat(srcs, 0),
                torch.cat(tgts, 0), torch.cat(owns, 0), torch.cat(cnts, 0),
                None, None, None)

    def _embed_claims(s, x_all, codes, code_idx, is_tgt_all):
        dev = x_all.device
        dt = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else s.target_emb.dtype
        x_aug = s._preprocess(x_all, dt)
        c_vec = codes[code_idx].to(dt)
        return (s.inp_norm(s.inp(x_aug)) + s.code_norm(s.code_proj(c_vec))
                + is_tgt_all[:, None].to(dt) * s.target_emb.to(dt))

    def _pool_queries_core(s, h, x_all, owner_all, N_tok, return_alpha=True):
        """Disjoint-partition flat segmented softmax pool (flat4_v2): collapses all n_queries mutually exclusive
        semantic partitions into slot = owner * nq + part_id (size N_tok * nq), cutting scatter_reduce_ and
        index_add_ atomic traffic by nq (4-5x) while keeping cuBLAS einsum+gather for zero qp.grad atomics."""
        C_tot = h.shape[0]
        dev = h.device
        nq = s.n_queries
        hn = s.pool_norm(h)
        part_mask = s._partition_masks(x_all)  # (C_tot, nq) mutually exclusive
        has_part = part_mask.any(dim=-1)  # (C_tot,)
        part_id = part_mask.to(torch.int64).argmax(dim=-1)  # (C_tot,) in [0, nq)
        slot = owner_all * nq + part_id  # (C_tot,) in [0, N_tok * nq)
        N_q = N_tok * nq
        qp = s.pool_q_norm(s.pool_wq(s.query.to(hn.dtype)).view(nq, s.hc, s.dh))
        kp = s.pool_k_norm(s.pool_wk(hn).view(C_tot, s.hc, s.dh))
        vp = s.pool_wv(hn).view(C_tot, s.hc, s.dh)
        with torch.autocast(dev.type, enabled=False):
            # GEMM over all nq queries (avoids C_tot-way atomic collisions on qp.grad) then gather active partition
            scores_all = torch.einsum("qhd,chd->cqh", qp.float(), kp.float()) * (s.dh ** -0.5)
            scores = scores_all.gather(1, part_id[:, None, None].expand(C_tot, 1, s.hc)).squeeze(1)  # (C_tot, hc)
            cnt_q = torch.zeros(N_q, device=dev, dtype=torch.int32)
            cnt_q.index_add_(0, slot, has_part.to(torch.int32))
            anyk_q = cnt_q > 0  # (N_q,)
            with torch.no_grad():
                sc_det = scores.detach().masked_fill(~has_part[:, None], float("-inf"))
                max_val = torch.full((N_q, s.hc), float("-inf"), device=dev, dtype=torch.float32)
                max_val.scatter_reduce_(0, slot[:, None].expand(C_tot, s.hc),
                                        sc_det, reduce="amax", include_self=True)
                max_val = torch.where(anyk_q[:, None], max_val, torch.zeros_like(max_val))
            diff = torch.where(has_part[:, None], scores - max_val[slot], torch.zeros_like(scores))
            w_un = torch.where(has_part[:, None], torch.exp(diff), torch.zeros_like(scores))
            denom = torch.zeros((N_q, s.hc), device=dev, dtype=torch.float32)
            denom.index_add_(0, slot, w_un)
            alpha_flat = w_un / denom[slot].clamp(min=1e-12)  # (C_tot, hc)
            alpha_dt = alpha_flat.to(vp.dtype)
            # Single index_add_ across all partitions (nq x less atomic traffic than nq-loop)
            acc_q = torch.zeros((N_q, s.hc, s.dh), device=dev, dtype=vp.dtype)
            acc_q.index_add_(0, slot, alpha_dt.unsqueeze(-1) * vp)
        accs_q = acc_q.view(N_tok, nq, s.cd)
        anyk = anyk_q.view(N_tok, nq)
        o_q = s.pool_wo(accs_q)  # (N_tok, nq, cd)
        outs = torch.where(anyk[..., None], o_q, s.absent.to(o_q.dtype)[None]).reshape(N_tok, nq * s.cd)
        tok = s.proj(s.proj_norm(outs))  # (N_tok, d)
        if not return_alpha:
            return tok, hn, anyk, None
        alpha_out = torch.zeros((C_tot, nq, s.hc), device=dev, dtype=torch.float32)
        alpha_out.scatter_(1, part_id[:, None, None].expand(C_tot, 1, s.hc), alpha_flat[:, None, :])
        return tok, hn, anyk, alpha_out

    def _pool_queries(s, h, x_all, owner_all, N_tok):
        tok, hn, _, _ = s._pool_queries_core(h, x_all, owner_all, N_tok, return_alpha=False)
        return tok, hn

    def forward(s, b, return_aux=False):
        B, T = b["mem_kind"].shape
        Q = b["q_mask"].shape[1]
        codes = b["codes"]
        dev = codes.device
        nq = s.n_queries
        m_x, m_code, _, _, m_owner, m_cnt, m_acnt, m_min, m_max = s._unpack_group(b, "mem", dev)
        q_x, q_code, q_src, q_target, q_owner, q_cnt, q_acnt, q_min, q_max = s._unpack_group(b, "q", dev)
        C_mem = m_x.shape[0]
        x_all = torch.cat([m_x, q_x], dim=0)
        code_idx = torch.cat([m_code, q_code], dim=0)
        is_tgt_all = torch.cat([torch.zeros(C_mem, dtype=torch.bool, device=dev), q_target], dim=0)
        owner_all = torch.cat([m_owner, B * T + q_owner], dim=0)
        C_tot = x_all.shape[0]
        if C_tot > 0:
            if m_acnt is not None and q_acnt is not None and m_min is not None and q_min is not None:
                active_cnt = torch.cat([m_acnt, q_acnt], dim=0)
                offsets = F.pad(active_cnt.cumsum(0), (1, 0))
                mins = [v for v in (m_min, q_min) if v > 0]
                min_l = min(mins) if mins else 0
                max_l = max(m_max, q_max)
            else:
                all_cnt = torch.cat([m_cnt, q_cnt], dim=0)
                active_cnt = all_cnt[all_cnt > 0]
                offsets = F.pad(active_cnt.cumsum(0), (1, 0))
                min_l, max_l = torch.stack([active_cnt.min(), active_cnt.max()]).tolist()
        else:
            offsets, min_l, max_l = None, 0, 0
        # Step 0 feature preprocessing + embedding
        h = s._embed_claims(x_all, codes, code_idx, is_tgt_all)
        use_ckpt = s.grad_checkpoint and s.training and torch.is_grad_enabled() and C_tot > 0
        for lay in s.layers:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(lay, h, offsets, min_l, max_l, use_reentrant=False)
            else:
                h = lay(h, offsets, min_l, max_l)
        N_tok = B * T + B * Q
        aux = None
        if C_tot > 0:
            if return_aux:
                tok, hn, anyk, alpha = s._pool_queries_core(h, x_all, owner_all, N_tok)
                with torch.no_grad():
                    max_w = torch.zeros((N_tok, nq), device=dev, dtype=torch.float32)
                    max_w.scatter_reduce_(0, owner_all[:, None].expand(C_tot, nq),
                                          alpha.mean(-1), reduce="amax", include_self=True)
                    aux = {"anyk_frac": anyk.float().mean(0).detach(),
                           "attn_max": (max_w * anyk.float()).sum(0) / anyk.float().sum(0).clamp(min=1.0)}
            else:
                tok, hn = s._pool_queries(h, x_all, owner_all, N_tok)
        else:
            hn = s.pool_norm(h)
            qp = s.pool_q_norm(s.pool_wq(s.query.to(hn.dtype)).view(nq, s.hc, s.dh))
            kp = s.pool_k_norm(s.pool_wk(hn).view(0, s.hc, s.dh))
            vp = s.pool_wv(hn).view(0, s.hc, s.dh)
            z_touch = (qp.sum() + kp.sum() + vp.sum()).to(hn.dtype) * 0.0
            accs_q = torch.zeros((N_tok, nq, s.cd), device=dev, dtype=hn.dtype) + z_touch
            o_q = s.pool_wo(accs_q) * 0.0
            outs = (o_q + s.absent.to(o_q.dtype)[None]).reshape(N_tok, nq * s.cd)
            tok = s.proj(s.proj_norm(outs))
            if return_aux:
                aux = {"anyk_frac": torch.zeros(nq, device=dev), "attn_max": torch.zeros(nq, device=dev)}
        mem = tok[:B * T].view(B, T, s.d)
        qv = tok[B * T:].view(B, Q, s.d)
        q_claims = (hn[C_mem:], q_owner, q_src, q_target, q_x)
        return mem, qv, q_claims, aux


def _prepare_ecov_ctx(row_t, q_t, row_mask, err, err_mask, q_lead, fc, fc_mask, q_mask, need_sort=False):
    """Precompute shared causal error-covariance context ONCE for both L0 and L6 heads."""
    dev = fc.device
    with torch.autocast(dev.type, enabled=False):
        B, Q, S = fc.shape
        R, Lc = err.shape[1], err.shape[3]
        a_bool = fc_mask & q_mask[..., None]
        a = a_bool.float()
        present = a.sum(dim=-1) > 0.5
        vis_row = row_mask[:, None, :] & (row_t.double()[:, None, :] <= q_t.double()[:, :, None])
        anyv = vis_row.any(dim=-1, keepdim=True)
        # Causal per-source lead-class fallback via single batched GEMM
        cnt_ql = torch.bmm(vis_row.float(), err_mask.float().reshape(B, R, S * Lc)).view(B, Q, S, Lc)
        ql_exp = q_lead[:, :, None, None].expand(B, Q, S, 1)
        lead_matched = cnt_ql.gather(-1, ql_exp).squeeze(-1) > 0.5
        l_sel = torch.where(lead_matched, q_lead[:, :, None].expand(B, Q, S), cnt_ql.argmax(dim=-1))
        l_idx = l_sel[:, :, None, :, None].expand(B, Q, R, S, 1)
        e_all = err.unsqueeze(1).expand(B, Q, R, S, Lc).gather(-1, l_idx).squeeze(-1).float()
        m_all = (err_mask.unsqueeze(1).expand(B, Q, R, S, Lc).gather(-1, l_idx).squeeze(-1) & vis_row[..., None]).float()
        e_all = torch.where(m_all > 0.5, e_all, torch.zeros_like(e_all))
        lead_matched_frac = (lead_matched.float() * a).sum(dim=-1) / a.sum(dim=-1).clamp(min=1.0)
        # Causal row-lag ALiBi dr = (r_last(q) - r).clamp(min=0)
        r_idx = torch.arange(R, device=dev, dtype=torch.float32)
        r_vis = torch.where(vis_row, r_idx[None, None, :], torch.full((B, Q, R), -1.0, device=dev))
        r_last = r_vis.amax(dim=-1, keepdim=True).clamp(min=0.0)
        dr = (r_last - r_idx[None, None, :]).clamp(min=0.0)
        pair = a[..., :, None] * a[..., None, :]
        eye = torch.eye(S, device=dev, dtype=torch.float32)
        ctx = {
            "a_bool": a_bool, "a": a, "present": present, "vis_row": vis_row, "anyv": anyv,
            "e_all": e_all, "m_all": m_all, "lead_matched_frac": lead_matched_frac,
            "dr": dr, "pair": pair, "eye": eye, "fc_f": fc.float(),
        }
        if need_sort:
            # Sort err ONCE on (B, Lc, S, R) (~0.05ms on GPU!) and gather per-question selected lead
            err_p = err.permute(0, 3, 2, 1).float().contiguous()
            em_p = err_mask.permute(0, 3, 2, 1).contiguous()
            err_key = torch.where(em_p, err_p, torch.full_like(err_p, float("inf")))
            e_sorted_l, idx_l = torch.sort(err_key, dim=-1)  # (B, Lc, S, R)
            ls_idx = l_sel.transpose(1, 2)[..., None].expand(B, S, Q, R)
            e_sorted_q = e_sorted_l.transpose(1, 2).gather(2, ls_idx).transpose(1, 2).contiguous()  # (B, Q, S, R)
            e_sort_idx = idx_l.transpose(1, 2).gather(2, ls_idx).transpose(1, 2).contiguous()       # (B, Q, S, R)
            e_sorted_val = torch.where(torch.isfinite(e_sorted_q), e_sorted_q, torch.zeros_like(e_sorted_q))
            ctx["e_sorted_q"] = e_sorted_q
            ctx["e_sort_idx"] = e_sort_idx
            ctx["e_sorted_val"] = e_sorted_val
            ctx["e_all_t"] = e_all.transpose(-1, -2).contiguous()
            ctx["m_all_t"] = m_all.transpose(-1, -2).contiguous()
    return ctx


@torch.no_grad()
def _weighted_median_and_mad_presorted(e_sorted_val, e_sort_idx, e_all_t, w_hub, m_all_t):
    """Exact 50%-breakdown vectorized weighted median and exact weighted MAD (1.4826 * wmed(|e - med|)) in float32.
    Uses presorted e_sorted_val (B, Q, S, R) for med_s and a single contiguous sort + searchsorted for mad_s
    under torch.no_grad() (zero Python loops, zero 5D mask allocations, 100% causal, zero NaNs)."""
    R = e_sorted_val.shape[-1]
    wm_t = w_hub[:, :, :, None, :] * m_all_t[:, :, None, :, :]  # (B, Q, Hh, S, R) contiguous
    w_s = wm_t.gather(-1, e_sort_idx[:, :, None, :, :].expand_as(wm_t))
    cs = torch.cumsum(w_s, dim=-1)
    tot = cs[..., -1:]  # (B, Q, Hh, S, 1)
    has = tot[..., 0] > 1e-12
    half = 0.5 * tot
    i_lo = torch.searchsorted(cs, (half - 1e-7 * tot).clamp(min=0.0), right=False).clamp(max=R - 1)
    i_hi = torch.searchsorted(cs, half + 1e-7 * tot, right=True).clamp(max=R - 1)
    ev_exp = e_sorted_val[:, :, None, :, :].expand_as(cs)
    med = torch.where(has[..., None], 0.5 * (ev_exp.gather(-1, i_lo) + ev_exp.gather(-1, i_hi)), torch.zeros_like(tot))
    d = (e_all_t[:, :, None, :, :] - med).abs()
    d_key = torch.where(wm_t > 0.0, d, torch.full_like(d, float("inf")))
    d_s, d_idx = torch.sort(d_key, dim=-1)
    wd_s = wm_t.gather(-1, d_idx)
    csd = torch.cumsum(wd_s, dim=-1)
    j_lo = torch.searchsorted(csd, (half - 1e-7 * tot).clamp(min=0.0), right=False).clamp(max=R - 1)
    j_hi = torch.searchsorted(csd, half + 1e-7 * tot, right=True).clamp(max=R - 1)
    dv = torch.where(torch.isfinite(d_s), d_s, torch.zeros_like(d_s))
    mad = 1.4826 * 0.5 * (dv.gather(-1, j_lo) + dv.gather(-1, j_hi))
    return med[..., 0], torch.where(has, mad[..., 0], torch.zeros_like(mad[..., 0]))


class _PSDProject(torch.autograd.Function):
    """Exact symmetric PSD projection A -> V diag(max(lam, ridge)) V^T with Daleckii-Krein Loewner
    divided-difference backward (100% NaN-free under repeated/degenerate eigenvalues such as I_S)."""

    @staticmethod
    def forward(ctx, A, ridge):
        evals, evecs = torch.linalg.eigh(A)
        r = ridge.expand_as(evals)
        clamped = torch.maximum(evals, r)
        out = torch.matmul(evecs * clamped[..., None, :], evecs.transpose(-1, -2))
        out = 0.5 * (out + out.transpose(-1, -2))
        ctx.save_for_backward(evals, evecs, r)
        ctx.ridge_shape = ridge.shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        evals, evecs, r = ctx.saved_tensors
        G = 0.5 * (grad_out + grad_out.transpose(-1, -2))
        M = torch.matmul(evecs.transpose(-1, -2), torch.matmul(G, evecs))
        f_l = torch.maximum(evals, r)
        dl = evals[..., :, None] - evals[..., None, :]
        df_num = f_l[..., :, None] - f_l[..., None, :]
        mid_df = (0.5 * (evals[..., :, None] + evals[..., None, :]) > r[..., :, None]).to(evals.dtype)
        near = dl.abs() <= 1e-6
        dl_safe = torch.where(near, torch.ones_like(dl), dl)
        D = torch.where(near, mid_df, df_num / dl_safe)
        grad_A = torch.matmul(evecs, torch.matmul(D * M, evecs.transpose(-1, -2)))
        grad_A = 0.5 * (grad_A + grad_A.transpose(-1, -2))
        m_diag = torch.diagonal(M, dim1=-2, dim2=-1)
        grad_r = m_diag * (evals <= r).to(evals.dtype)
        r_shape = ctx.ridge_shape
        while grad_r.ndim > len(r_shape):
            grad_r = grad_r.sum(dim=0)
        for dim, sz in enumerate(r_shape):
            if sz == 1 and grad_r.shape[dim] != 1:
                grad_r = grad_r.sum(dim=dim, keepdim=True)
        return grad_A, grad_r


class MultiHeadErrorCovV2(nn.Module):
    """EventPFN-V2/V2.1 Multi-Head Error Covariance (L0 4H Unconditional Recency or L6 2H Contextualized).
    Fully vectorized across heads in float32 outside autocast, float64 timestamps, causal per-source lead-class
    fallback, causal row-lag ALiBi, Kish n_eff, Raw + Huber with unremoved bias re-added, geometric-mean EB variance.
    When ecov_v21=True: 50%-breakdown weighted median/MAD robust M-step + pairwise-overlap correlation shrinkage
    with exact Daleckii-Krein PSD eigenvalue-floor projection (ridge >= 0.02, learnable) before Cholesky."""

    def __init__(s, d, n_heads=4, contextual=False, dk=64, ecov_v21=False):
        super().__init__()
        s.d, s.n_heads, s.contextual, s.dk = int(d), int(n_heads), bool(contextual), int(dk)
        s.ecov_v21 = bool(ecov_v21)
        if not contextual:
            assert n_heads == 4
            s.is_huber = (False, True, False, True)
            hl_init = [16.0, 64.0, 256.0, 1024.0]
        else:
            assert n_heads == 2
            s.is_huber = (False, True)
            hl_init = [64.0, 512.0]
            s.q_norm = RMSNorm(d, eps=1e-6)
            s.k_norm = RMSNorm(d, eps=1e-6)
            s.wq = nn.Linear(d, n_heads * dk, bias=False)
            s.wk = nn.Linear(d, n_heads * dk, bias=False)
        s._raw_idx = [i for i, h in enumerate(s.is_huber) if not h]
        s._hub_idx = [i for i, h in enumerate(s.is_huber) if h]
        order = s._raw_idx + s._hub_idx
        inv_order = [0] * n_heads
        for pos, orig in enumerate(order):
            inv_order[orig] = pos
        s._inv_order = inv_order
        n_hub = len(s._hub_idx)
        s.log_slope = nn.Parameter(torch.tensor([math.log(math.log(2.0) / hl) for hl in hl_init], dtype=torch.float32))
        s.log_kappa_0 = nn.Parameter(torch.full((n_heads,), math.log(4.0), dtype=torch.float32))
        kr_init = 4.0 if s.ecov_v21 else 8.0
        s.log_kappa_r = nn.Parameter(torch.full((n_heads,), math.log(kr_init), dtype=torch.float32))
        s.log_sigma_prior2 = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
        if s.ecov_v21:
            # ridge = 0.02 + 0.48 * sigmoid(log_ridge) in (0.02, 0.50); init ~0.04 (-log(23))
            s.log_ridge = nn.Parameter(torch.full((n_heads,), -math.log(23.0), dtype=torch.float32))
        if n_hub > 0:
            s.log_delta = nn.Parameter(torch.full((n_hub,), math.log(1.345), dtype=torch.float32))
            s.log_kappa_b = nn.Parameter(torch.full((n_hub,), math.log(8.0), dtype=torch.float32))
        s.out_proj = nn.Linear(7 * n_heads, d)
        nn.init.zeros_(s.out_proj.weight)
        nn.init.zeros_(s.out_proj.bias)

    def forward(s, qv, rowv, row_t, q_t, row_mask, err, err_mask, q_lead, fc, fc_mask, q_mask, ctx=None):
        dev = qv.device
        out_dt = qv.dtype
        with torch.autocast(dev.type, enabled=False):
            if ctx is None:
                ctx = _prepare_ecov_ctx(row_t, q_t, row_mask, err, err_mask, q_lead, fc, fc_mask, q_mask,
                                        need_sort=s.ecov_v21)
            elif s.ecov_v21 and "e_sorted_q" not in ctx:
                ctx = _prepare_ecov_ctx(row_t, q_t, row_mask, err, err_mask, q_lead, fc, fc_mask, q_mask,
                                        need_sort=True)
            B, Q, S = fc.shape
            R = err.shape[1]
            H = s.n_heads
            a_bool, a, present = ctx["a_bool"], ctx["a"], ctx["present"]
            vis_row, anyv = ctx["vis_row"], ctx["anyv"]
            e_all, m_all = ctx["e_all"], ctx["m_all"]
            dr, pair, eye, fc_f = ctx["dr"], ctx["pair"], ctx["eye"], ctx["fc_f"]
            lead_matched_frac = ctx["lead_matched_frac"]

            slopes = torch.exp(s.log_slope.clamp(-12.0, 2.0))
            # Batched logits across all H heads: (B, Q, H, R)
            logits = -slopes[None, None, :, None] * dr[:, :, None, :]
            if s.contextual:
                Q_c = s.wq(s.q_norm(qv.float())).view(B, Q, H, s.dk).permute(0, 2, 1, 3)  # (B, H, Q, dk)
                K_c = s.wk(s.k_norm(rowv.float())).view(B, R, H, s.dk).permute(0, 2, 1, 3)  # (B, H, R, dk)
                content = torch.matmul(Q_c, K_c.transpose(-1, -2)).permute(0, 2, 1, 3) * (s.dk ** -0.5)
                logits = logits + content
            sc = logits.masked_fill(~vis_row[:, :, None, :], float("-inf")).masked_fill(~anyv[:, :, None, :], 0.0)
            om = torch.softmax(sc, dim=-1) * anyv[:, :, None, :].float()  # (B, Q, H, R)
            n_tot = 1.0 / (om * om).sum(dim=-1).clamp(min=1e-12)  # (B, Q, H)
            w_r = n_tot[..., None] * om  # (B, Q, H, R)
            # N_s via single batched matmul: (B, Q, H, R) @ (B, Q, R, S) -> (B, Q, H, S)
            N_s = torch.matmul(w_r, m_all)

            # Raw heads (batched, alternating even indices 0::2)
            w_raw = w_r[:, :, 0::2, :]  # (B, Q, Hr, R)
            b_raw = torch.zeros((B, Q, w_raw.shape[2], S), device=dev, dtype=torch.float32)
            # G_raw = (w_raw * e_all)^T @ e_all, e_all already masked by m_all
            G_raw = torch.matmul((w_raw[..., None] * e_all[:, :, None, :, :]).transpose(-1, -2),
                                 e_all[:, :, None, :, :])  # (B, Q, Hr, S, S)

            # Huber heads (batched, alternating odd indices 1::2)
            w_hub = w_r[:, :, 1::2, :]  # (B, Q, Hh, R)
            N_hub = N_s[:, :, 1::2, :]  # (B, Q, Hh, S)
            N_safe = N_hub.clamp(min=1e-12)
            wm_hub = w_hub[..., None] * m_all[:, :, None, :, :]  # (B, Q, Hh, R, S)
            delta_m = torch.exp(s.log_delta.clamp(-4.0, 4.0))[None, None, :, None]
            if s.ecov_v21:
                med_s, mad_s = _weighted_median_and_mad_presorted(
                    ctx["e_sorted_val"], ctx["e_sort_idx"], ctx["e_all_t"], w_hub, ctx["m_all_t"]
                )
                diff_med = e_all[:, :, None, :, :] - med_s[:, :, :, None, :]
                thr_s = (delta_m * mad_s.detach()).clamp(min=1e-4)
                mu_hub = med_s + (wm_hub * (thr_s[:, :, :, None, :] * torch.tanh(diff_med / thr_s[:, :, :, None, :]))).sum(dim=-2) / N_safe
            else:
                e_bar = torch.matmul(w_hub, e_all) / N_safe  # (B, Q, Hh, S)
                diff_bar = e_all[:, :, None, :, :] - e_bar[:, :, :, None, :]
                mad_s = 1.2533 * (wm_hub * diff_bar.abs()).sum(dim=-2) / N_safe
                thr_s = (delta_m * mad_s.detach()).clamp(min=1e-4)
                mu_hub = e_bar + (wm_hub * (thr_s[:, :, :, None, :] * torch.tanh(diff_bar / thr_s[:, :, :, None, :]))).sum(dim=-2) / N_safe
            kb = torch.exp(s.log_kappa_b.clamp(-6.0, 8.0))[None, None, :, None]
            b_hub = (N_hub / (N_hub + kb).clamp(min=1e-12)) * mu_hub
            u_tilde = thr_s[:, :, :, None, :] * torch.tanh((e_all[:, :, None, :, :] - mu_hub[:, :, :, None, :]) / thr_s[:, :, :, None, :])
            E_c_hub = m_all[:, :, None, :, :] * (u_tilde + (mu_hub - b_hub)[:, :, :, None, :])
            G_hub = torch.matmul((w_hub[..., None] * E_c_hub).transpose(-1, -2), E_c_hub)  # (B, Q, Hh, S, S)

            # Reassemble in canonical alternating head order [raw0, hub0, raw1, hub1, ...]
            G = torch.stack([G_raw, G_hub], dim=3).flatten(2, 3)          # (B, Q, H, S, S)
            b_all = torch.stack([b_raw, b_hub], dim=3).flatten(2, 3)      # (B, Q, H, S)

            # Batched EB variance, overlap-shrunk correlation, and Cholesky solve across ALL H heads!
            G_ss = torch.diagonal(G, dim1=-2, dim2=-1).clamp(min=0.0)  # (B, Q, H, S)
            a_h = a[:, :, None, :]                                     # (B, Q, 1, S)
            ab_h = a_bool[:, :, None, :]                               # (B, Q, 1, S)
            pres_h = present[:, :, None]                               # (B, Q, 1)
            k0 = torch.exp(s.log_kappa_0.clamp(-6.0, 8.0))[None, None, :, None]
            kr = torch.exp(s.log_kappa_r.clamp(-6.0, 8.0))[None, None, :, None]
            sp2 = torch.exp(s.log_sigma_prior2.clamp(-8.0, 8.0))[None, None, :]

            has_obs = (N_s > 1e-6) & ab_h                              # (B, Q, H, S)
            v_s = (G_ss / N_s.clamp(min=1e-12)).clamp(min=1e-6)
            log_v = torch.where(has_obs, torch.log(v_s), torch.zeros_like(v_s))
            n_has = has_obs.float().sum(dim=-1)                        # (B, Q, H)
            sigma_02 = torch.where(n_has > 0.5, torch.exp(log_v.sum(dim=-1) / n_has.clamp(min=1.0)),
                                   sp2.expand_as(n_has))
            sigma_s2 = (G_ss + k0 * sigma_02[..., None]) / (N_s + k0).clamp(min=1e-12)
            sigma_s = sigma_s2.clamp(min=1e-8).sqrt()

            pair_h = pair[:, :, None, :, :]
            if s.ecov_v21:
                N_st = torch.matmul((w_r[..., None] * m_all[:, :, None, :, :]).transpose(-1, -2),
                                    m_all[:, :, None, :, :])           # (B, Q, H, S, S)
                V_raw_i = torch.matmul((w_raw[..., None] * (e_all[:, :, None, :, :] ** 2)).transpose(-1, -2),
                                       m_all[:, :, None, :, :])
                V_hub_i = torch.matmul((w_hub[..., None] * (E_c_hub ** 2)).transpose(-1, -2),
                                       m_all[:, :, None, :, :])
                V_st_i = torch.stack([V_raw_i, V_hub_i], dim=3).flatten(2, 3).clamp(min=0.0)
                V_st_j = V_st_i.transpose(-1, -2)
                kr_mat = kr[..., None]                                 # (1, 1, H, 1, 1)
                denom_r = ((V_st_i + kr_mat * sigma_s2[..., :, None])
                           * (V_st_j + kr_mat * sigma_s2[..., None, :])).clamp(min=1e-12).sqrt()
                R_raw = torch.where(N_st > 1e-12, G / denom_r, torch.zeros_like(G))
                R_mat = 0.5 * (R_raw + R_raw.transpose(-1, -2))
                R_mat = R_mat * (1.0 - eye) + eye
                R_sym = R_mat * pair_h + eye * (1.0 - pair_h)
                ridge = (0.02 + 0.48 * torch.sigmoid(s.log_ridge))[None, None, :, None]
                R_psd = _PSDProject.apply(R_sym, ridge)
                d_psd = torch.diagonal(R_psd, dim1=-2, dim2=-1).clamp(min=1e-6).sqrt()
                R_act = R_psd / (d_psd[..., :, None] * d_psd[..., None, :])
                R_act = R_act * pair_h + eye * (1.0 - pair_h)          # (B, Q, H, S, S)
            else:
                d_s = (G_ss + kr * sigma_s2).clamp(min=1e-12).sqrt()
                R_mat = G / (d_s[..., :, None] * d_s[..., None, :])
                R_mat = R_mat * (1.0 - eye) + eye
                R_reg = (1.0 - 1e-3) * R_mat + 1e-3 * eye
                R_act = R_reg * pair_h + eye * (1.0 - pair_h)          # (B, Q, H, S, S)
            L_ch, _ = torch.linalg.cholesky_ex(R_act, check_errors=False)
            sig_safe = sigma_s.clamp(min=1e-4)
            u = (a_h / sig_safe)                                       # (B, Q, H, S)
            v_tr = torch.linalg.solve_triangular(L_ch, u[..., None], upper=False)[..., 0]
            tot = (v_tr * v_tr).sum(dim=-1)                            # (B, Q, H)
            var_all = torch.where(pres_h, 1.0 / tot.clamp(min=1e-12), torch.ones_like(tot))
            y_tr = torch.linalg.solve_triangular(L_ch.transpose(-1, -2), v_tr[..., None], upper=True)[..., 0]
            x_tr = (y_tr / sig_safe) * a_h
            w_all = x_tr / tot.clamp(min=1e-12)[..., None]             # (B, Q, H, S)

            fc_eff = fc_f[:, :, None, :] + b_all                       # (B, Q, H, S)
            pres_f = pres_h.float()
            comb_all = (w_all * fc_eff).sum(dim=-1) * pres_f           # (B, Q, H)
            iv = a_h / sigma_s2.clamp(min=1e-8)
            piv_all = iv / iv.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            sp2_all = (piv_all * (fc_eff - comb_all[..., None]) ** 2).sum(dim=-1) * pres_f
            neff_mean = (N_s * a_h).sum(dim=-1) / a_h.sum(dim=-1).clamp(min=1.0)
            heh_all = has_obs.any(dim=-1)                              # (B, Q, H)
            lmf_h = lead_matched_frac[:, :, None].expand(B, Q, H)
            f_all = torch.stack([
                comb_all,
                torch.log(var_all.clamp(min=1e-8)) * pres_f,
                torch.log1p(sp2_all.clamp(min=1e-8).sqrt()) * pres_f,
                torch.log1p(neff_mean.clamp(min=0.0)),
                pres_f.expand(B, Q, H),
                heh_all.float(),
                lmf_h,
            ], dim=-1)                                                 # (B, Q, H, 7)
            f_cat = f_all.reshape(B, Q, 7 * H)
            has_err_hist = heh_all.any(dim=-1)
        feat_out = s.out_proj(f_cat.to(s.out_proj.weight.dtype)).to(out_dt)
        res = {
            "feat": feat_out,
            "comb": comb_all,
            "var": var_all,
            "spread2": sp2_all,
            "present": present,
            "has_err_hist": has_err_hist,
            "w": w_all,
            "b": b_all,
            "p_iv": piv_all,
            "R_act": R_act.detach(),
        }
        if s.ecov_v21:
            res["med_hub"] = med_s.detach()
            res["mad_hub"] = mad_s.detach()
            res["G_hub"] = G_hub.detach()
        if s.contextual:
            res["w_raw"] = w_all[:, :, 0]
            res["w_hub"] = w_all[:, :, 1]
            res["b_hub"] = b_all[:, :, 1]
            res["p_iv_mean"] = 0.5 * (piv_all[:, :, 0] + piv_all[:, :, 1])
        return res


class DepthAttnRes(nn.Module):
    """Block AttnRes depth mixer: RMSNorm on keys ONLY (not values), zero-init depth query.
    Avoids stacking states into an (M, B, N, d) duplicate tensor; checkpoints key norms under full grad_checkpoint."""

    def __init__(s, d, grad_checkpoint=True):
        super().__init__()
        s.k_norm = RMSNorm(d, eps=1e-6)
        s.w_depth = nn.Parameter(torch.zeros(d))
        s.grad_checkpoint = bool(grad_checkpoint)

    def _mix(s, *states):
        dt = states[0].dtype
        wd = s.w_depth.to(dt)[None, :]
        logits = torch.stack([F.linear(s.k_norm(st), wd).squeeze(-1).float() for st in states], dim=0)  # (M, B, N)
        alpha = torch.softmax(logits, dim=0).to(dt)
        out = alpha[0].unsqueeze(-1) * states[0]
        for i in range(1, len(states)):
            out = out + alpha[i].unsqueeze(-1) * states[i]
        return out

    def forward(s, states):
        if len(states) == 1:
            return states[0]
        if s.grad_checkpoint and s.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(s._mix, *states, use_reentrant=False)
        return s._mix(*states)


class BlockV2(nn.Module):
    """EventPFN-V2 body block: RMSNorm + QK-Norm (pre-RoPE) + Hybrid Gated DiffAttn + Value Residual + SwiGLU."""

    def __init__(s, d, heads, layer_idx, diff_heads=2, diff_from_layer=6, swiglu_hidden=None):
        super().__init__()
        assert d % heads == 0
        s.d, s.H, s.dh, s.layer_idx = d, heads, d // heads, int(layer_idx)
        s.D = min(int(diff_heads), heads) if layer_idx >= int(diff_from_layer) else 0
        s.S = heads - s.D
        H_qk = s.S + 2 * s.D
        s.norm1 = RMSNorm(d, eps=1e-6)
        s.norm2 = RMSNorm(d, eps=1e-6)
        s.wq = nn.Linear(d, H_qk * s.dh, bias=False)
        s.wk = nn.Linear(d, H_qk * s.dh, bias=False)
        s.wv = nn.Linear(d, heads * s.dh, bias=False)
        s.wg = nn.Linear(d, heads, bias=True)
        nn.init.zeros_(s.wg.bias)
        s.wo = nn.Linear(heads * s.dh, d, bias=False)
        s.q_norm = RMSNorm(s.dh, eps=1e-6)
        s.k_norm = RMSNorm(s.dh, eps=1e-6)
        if layer_idx >= 1:
            s.alpha_logit = nn.Parameter(torch.zeros(heads))
        if s.D > 0:
            p_init = min(0.9, (0.8 - 0.6 * math.exp(-0.3 * layer_idx)) / 0.95)
            logit_init = math.log(p_init / (1.0 - p_init))
            s.lam_logit = nn.Parameter(torch.full((s.D,), logit_init, dtype=torch.float32))
            s.lam_init_scale = float(1.0 - 0.95 * p_init)
            s.diff_rms_norm = RMSNorm(s.dh, eps=1e-6)
        s.ffn = SwiGLU(d, _swiglu_hidden(d, swiglu_hidden))

    def attn_delta(s, h, mask, cos, sin, v0=None):
        B, N, d = h.shape
        H_qk = s.S + 2 * s.D
        xn = s.norm1(h)
        q = s.q_norm(s.wq(xn).view(B, N, H_qk, s.dh).transpose(1, 2))
        k = s.k_norm(s.wk(xn).view(B, N, H_qk, s.dh).transpose(1, 2))
        v = s.wv(xn).view(B, N, s.H, s.dh).transpose(1, 2)
        if v0 is None:
            v_out0 = v
        else:
            alpha = torch.sigmoid(s.alpha_logit).to(v.dtype)[None, :, None, None]
            v = (1.0 - alpha) * v + alpha * v0
            v_out0 = v0
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if s.D > 0:
            v_pack = torch.cat([v[:, :s.S], v[:, s.S:], v[:, s.S:]], dim=1).contiguous()
        else:
            v_pack = v
        if isinstance(mask, torch.Tensor):
            o_pack = F.scaled_dot_product_attention(q, k, v_pack, attn_mask=mask)
        else:
            o_pack = _flex_fn()(q, k, v_pack, block_mask=mask)
        if s.D > 0:
            o_std = o_pack[:, :s.S]
            o1 = o_pack[:, s.S:s.S + s.D]
            o2 = o_pack[:, s.S + s.D:]
            lam = (0.95 * torch.sigmoid(s.lam_logit)).to(o1.dtype)[None, :, None, None]
            o_diff = s.diff_rms_norm(o1 - lam * o2) * s.lam_init_scale
            o = torch.cat([o_std, o_diff], dim=1) if s.S > 0 else o_diff
        else:
            o = o_pack
        g = torch.sigmoid(s.wg(xn)).transpose(1, 2).unsqueeze(-1)  # (B, H, N, 1)
        o = (o * g).transpose(1, 2).reshape(B, N, d)
        return s.wo(o), v_out0

    def ffn_delta(s, h):
        return s.ffn(s.norm2(h))


class StmtCrossAttn(nn.Module):
    """Causal question-to-statement cross-attention (L6-L11), reusing precomputed 2-coord RoPE, zero-init tanh gate."""

    def __init__(s, d, d_stmt, stmt_heads):
        super().__init__()
        assert d_stmt % stmt_heads == 0
        s.d, s.d_stmt, s.H, s.dh = d, d_stmt, stmt_heads, d_stmt // stmt_heads
        s.q_in_norm = RMSNorm(d, eps=1e-6)
        s.k_in_norm = RMSNorm(d, eps=1e-6)
        s.wq = nn.Linear(d, d_stmt, bias=False)
        s.wk = nn.Linear(d, d_stmt, bias=False)
        s.wv = nn.Linear(d, d_stmt, bias=False)
        s.wo = nn.Linear(d_stmt, d, bias=False)
        s.q_norm = RMSNorm(s.dh, eps=1e-6)
        s.k_norm = RMSNorm(s.dh, eps=1e-6)
        s.g_stmt = nn.Parameter(torch.zeros(()))

    def forward(s, x_q, x_stmt, safe_mask, any_vis, cos_q, sin_q, cos_s, sin_s):
        B, Q, _ = x_q.shape
        M_s = x_stmt.shape[1]
        qn = s.q_in_norm(x_q)
        kn = s.k_in_norm(x_stmt)
        q = s.q_norm(s.wq(qn).view(B, Q, s.H, s.dh).transpose(1, 2))
        k = s.k_norm(s.wk(kn).view(B, M_s, s.H, s.dh).transpose(1, 2))
        v = s.wv(kn).view(B, M_s, s.H, s.dh).transpose(1, 2)
        q = _apply_rope(q, cos_q, sin_q)
        k = _apply_rope(k, cos_s, sin_s)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask)
        o = o * any_vis[:, None, :, :].to(o.dtype)
        o = s.wo(o.transpose(1, 2).reshape(B, Q, s.d_stmt))
        return torch.tanh(s.g_stmt).to(o.dtype) * o


class ClaimReadoutV2(nn.Module):
    """Flat segmented multi-head cross-attention from x_q to question target/last claims enriched with L6 GLS."""

    def __init__(s, d, cd):
        super().__init__()
        hc = max(2, cd // 32)
        assert cd % hc == 0
        s.d, s.cd, s.hc, s.dh = d, cd, hc, cd // hc
        s.gls_proj = nn.Linear(4, cd)
        s.q_in_norm = RMSNorm(d, eps=1e-6)
        s.k_in_norm = RMSNorm(cd, eps=1e-6)
        s.wq = nn.Linear(d, cd, bias=False)
        s.wk = nn.Linear(cd, cd, bias=False)
        s.wv = nn.Linear(cd, cd, bias=False)
        s.wo = nn.Linear(cd, d, bias=False)
        s.q_norm = RMSNorm(s.dh, eps=1e-6)
        s.k_norm = RMSNorm(s.dh, eps=1e-6)

    def _forward_nonempty(s, x_q, q_h, q_owner, q_src, read_mask, w_raw, w_hub, b_hub, fc_mask):
        B, Q, d = x_q.shape
        BQ = B * Q
        Cq = q_h.shape[0]
        dev = x_q.device
        x_qf = x_q.reshape(BQ, d)
        S = w_raw.shape[-1]
        valid_src = q_src >= 0
        src_safe = q_src.clamp(min=0)
        wr_f = w_raw.reshape(BQ, S)
        wh_f = w_hub.reshape(BQ, S)
        bh_f = b_hub.reshape(BQ, S)
        fm_f = fc_mask.reshape(BQ, S).float()
        vf = valid_src.float()
        gls_c = torch.stack([
            wr_f[q_owner, src_safe] * vf,
            wh_f[q_owner, src_safe] * vf,
            bh_f[q_owner, src_safe] * vf,
            fm_f[q_owner, src_safe] * vf,
        ], dim=-1)
        h_enr = q_h + s.gls_proj(gls_c.to(q_h.dtype))
        kn = s.k_in_norm(h_enr)
        q = s.q_norm(s.wq(s.q_in_norm(x_qf)).view(BQ, s.hc, s.dh))
        k = s.k_norm(s.wk(kn).view(Cq, s.hc, s.dh))
        v = s.wv(kn).view(Cq, s.hc, s.dh)
        with torch.autocast(dev.type, enabled=False):
            scores = (q[q_owner].float() * k.float()).sum(dim=-1) * (s.dh ** -0.5)
            cnt = torch.zeros(BQ, device=dev, dtype=torch.int32)
            cnt.index_add_(0, q_owner, read_mask.to(torch.int32))
            anyk = cnt > 0
            with torch.no_grad():
                sc_det = scores.detach().masked_fill(~read_mask[:, None], float("-inf"))
                max_val = torch.full((BQ, s.hc), float("-inf"), device=dev, dtype=torch.float32)
                max_val.scatter_reduce_(0, q_owner[:, None].expand(Cq, s.hc), sc_det, reduce="amax", include_self=True)
                max_val = torch.where(anyk[:, None], max_val, torch.zeros_like(max_val))
            diff = torch.where(read_mask[:, None], scores - max_val[q_owner], torch.zeros_like(scores))
            w_un = torch.where(read_mask[:, None], torch.exp(diff), torch.zeros_like(scores))
            denom = torch.zeros((BQ, s.hc), device=dev, dtype=torch.float32)
            denom.index_add_(0, q_owner, w_un)
            alpha = w_un / denom[q_owner].clamp(min=1e-12)
            acc = torch.zeros((BQ, s.hc, s.dh), device=dev, dtype=torch.float32)
            acc.index_add_(0, q_owner, alpha[:, :, None] * v.float())
        out = s.wo(acc.reshape(BQ, s.cd).to(x_q.dtype)) * anyk[:, None].to(x_q.dtype)
        return out.view(B, Q, d)

    def forward(s, x_q, q_h, q_owner, q_src, read_mask, w_raw, w_hub, b_hub, fc_mask):
        if q_h.shape[0] > 0:
            return s._forward_nonempty(x_q, q_h, q_owner, q_src, read_mask, w_raw, w_hub, b_hub, fc_mask)
        B, Q, d = x_q.shape
        BQ = B * Q
        dev = x_q.device
        x_qf = x_q.reshape(BQ, d)
        gls_c = torch.zeros((0, 4), device=dev, dtype=q_h.dtype)
        kn = s.k_in_norm(q_h + s.gls_proj(gls_c))
        q = s.q_norm(s.wq(s.q_in_norm(x_qf)).view(BQ, s.hc, s.dh))
        k = s.k_norm(s.wk(kn).view(0, s.hc, s.dh))
        v = s.wv(kn).view(0, s.hc, s.dh)
        acc = (q.float() * 0.0) + (k.float().sum() * 0.0) + (v.float().sum() * 0.0)
        return (s.wo(acc.reshape(BQ, s.cd).to(x_q.dtype)) * 0.0).view(B, Q, d)


# ---- Exact all-positive rationalized Student-t / Normal bin log-probabilities ----

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_SQRT_PI = 0.5 * math.log(math.pi)
_GL2_A = 0.5 * (1.0 - 1.0 / math.sqrt(3.0))
_GL2_B = 0.5 * (1.0 + 1.0 / math.sqrt(3.0))


def _erfcx_safe(z):
    """Exact erfcx(z) for z >= 0: torch.special.erfcx on [0, 20], 4-level Mills continued fraction for z > 20."""
    z_lo = z.clamp(max=20.0)
    z_hi = z.clamp(min=20.0)
    cf = 1.0 / (math.sqrt(math.pi) * (z_hi + 0.5 / (z_hi + 1.0 / (z_hi + 1.5 / z_hi))))
    return torch.where(z <= 20.0, torch.special.erfcx(z_lo), cf)


def _log_bin_prob_t2(x, dx, s2=None):
    """Exact log(F_2(x + dx) - F_2(x)) for x >= 0, dx > 0. Strictly all-positive, cancellation-free, overflow-free."""
    y = x + dx
    if s2 is None:
        s2 = torch.full((), _SQRT2, device=x.device, dtype=x.dtype)
    elif s2.dtype != x.dtype:
        s2 = s2.to(x.dtype)
    A = torch.hypot(s2, x)
    B = torch.hypot(s2, y)
    r = A / B
    return (torch.log(dx) + torch.log(x + y) - torch.log(A) - 2.0 * torch.log(B)
            - torch.log((y * r + x).clamp(min=1e-30)))


def _log_bin_prob_t4(x, dx, two=None):
    """Exact log(F_4(x + dx) - F_4(x)) for x >= 0, dx > 0. Rescaled by 1/B to prevent float32 overflow."""
    y = x + dx
    if two is None:
        two = torch.full((), 2.0, device=x.device, dtype=x.dtype)
    elif two.dtype != x.dtype:
        two = two.to(x.dtype)
    A = torch.hypot(two, x)
    B = torch.hypot(two, y)
    inv_B = 1.0 / B
    r = A * inv_B
    r2 = r * r
    c2 = inv_B * inv_B
    sx = x * inv_B
    sy = y * inv_B
    num_poly = 12.0 * r2 * (r2 + 1.0) + 16.0 * c2 * (r2 * r2 + r2 + 1.0)
    den_poly = sy * (6.0 * c2 + sy * sy) * (r2 * r) + sx * (6.0 * c2 + sx * sx)
    return (torch.log(dx) + torch.log((sx + sy).clamp(min=1e-30)) + torch.log(num_poly.clamp(min=1e-30))
            - math.log(2.0) - 3.0 * torch.log(r.clamp(min=1e-30)) - 5.0 * torch.log(B)
            - torch.log(den_poly.clamp(min=1e-30)))


def _log_bin_prob_norm(x, dx):
    """Exact log(Phi(x + dx) - Phi(x)) for x >= 0, dx > 0: erfcx/Mills CF when delta > 0.05, 2-pt log-space
    Gauss-Legendre when delta <= 0.05."""
    y = x + dx
    delta = 0.5 * dx * (x + y)
    small = delta <= 0.05
    # 2-pt log-space Gauss-Legendre branch (exact to <1e-9 for delta <= 0.05)
    t1 = x + _GL2_A * dx
    t2 = x + _GL2_B * dx
    s1 = -(0.5 * t1 * t1).clamp(max=1e12)
    s2 = -(0.5 * t2 * t2).clamp(max=1e12)
    log_gl = torch.log(dx) - _LOG_SQRT_2PI - math.log(2.0) + torch.logaddexp(s1, s2)
    # erfcx / Mills-CF branch (safe pre-masked for delta > 0.05)
    zx = x * _INV_SQRT2
    zy = y * _INV_SQRT2
    ex_x = _erfcx_safe(zx)
    ex_y = _erfcx_safe(zy)
    delta_safe = torch.where(small, torch.ones_like(delta), delta.clamp(max=80.0))
    ratio = (torch.exp(-delta_safe) * (ex_y / ex_x.clamp(min=1e-30))).clamp(min=0.0, max=1.0 - 1e-7)
    log_erfcx = (-math.log(2.0) - (0.5 * x * x).clamp(max=1e12) + torch.log(ex_x.clamp(min=1e-30))
                 + torch.log1p(-ratio))
    return torch.where(small, log_gl, log_erfcx)


class StudentTResidualHead(nn.Module):
    """EventPFN-V2/V2.1 Two-Piece Split-Scale Student-t (nu in {2, 4, inf}) + Conv-Smoothed Residual Head with
    3-way masked softmax scale anchor [p_gls, p_band, p_none] and exact float32 rationalized bin probabilities.
    When parametric_only=True (for L6 auxiliary head): omits w_res/res_conv (~9K params).
    When res_conv_gated=True: width-aware inverse-bin-width normalized conv with zero-init tanh residual gate."""

    def __init__(s, d, bins, frame="level", edges=None, parametric_only=False, res_conv_gated=False, grad_checkpoint=True):
        super().__init__()
        s.d, s.bins, s.frame = int(d), int(bins), str(frame)
        s.parametric_only = bool(parametric_only)
        s.res_conv_gated = bool(res_conv_gated) and not s.parametric_only
        s.grad_checkpoint = bool(grad_checkpoint)
        s.w_gls_mix = nn.Linear(d, 6)
        nn.init.zeros_(s.w_gls_mix.weight)
        nn.init.zeros_(s.w_gls_mix.bias)
        s.w_gmu = nn.Linear(d, 1)
        nn.init.zeros_(s.w_gmu.weight)
        nn.init.constant_(s.w_gmu.bias, 2.0)
        s.w_dmu = nn.Linear(d, 1)
        nn.init.zeros_(s.w_dmu.weight)
        nn.init.zeros_(s.w_dmu.bias)
        s.w_scale = nn.Linear(d, 3)
        nn.init.zeros_(s.w_scale.weight)
        with torch.no_grad():
            s.w_scale.bias.copy_(torch.tensor([1.0, 0.0, -1.0]))
        s.c_spread = nn.Parameter(torch.zeros(()))
        s.w_dsig = nn.Linear(d, 1)
        nn.init.zeros_(s.w_dsig.weight)
        nn.init.zeros_(s.w_dsig.bias)
        s.w_skew = nn.Linear(d, 1)
        nn.init.zeros_(s.w_skew.weight)
        nn.init.zeros_(s.w_skew.bias)
        s.w_mix = nn.Linear(d, 3)
        nn.init.zeros_(s.w_mix.weight)
        nn.init.zeros_(s.w_mix.bias)
        if not s.parametric_only:
            s.w_res = nn.Linear(d, s.bins)
            nn.init.zeros_(s.w_res.weight)
            nn.init.zeros_(s.w_res.bias)
            s.res_conv = nn.Conv1d(1, 1, 5, padding=2, padding_mode="replicate", bias=False)
            with torch.no_grad():
                s.res_conv.weight.copy_(torch.tensor([[[0.06, 0.24, 0.40, 0.24, 0.06]]]))
            if s.res_conv_gated:
                s.res_conv_gate = nn.Parameter(torch.zeros(()))
        s.register_buffer("edges", torch.zeros(s.bins + 1, dtype=torch.float32), persistent=True)
        s.register_buffer("bin_a", torch.zeros(s.bins, dtype=torch.float32), persistent=True)
        s.register_buffer("bin_b", torch.zeros(s.bins, dtype=torch.float32), persistent=True)
        s.register_buffer("bin_w", torch.ones(s.bins, dtype=torch.float32), persistent=True)
        s.register_buffer("_s2", torch.tensor(_SQRT2, dtype=torch.float32), persistent=False)
        s.register_buffer("_two", torch.tensor(2.0, dtype=torch.float32), persistent=False)
        s.set_edges(np.linspace(-10.0, 10.0, s.bins + 1, dtype=np.float64) if edges is None else edges)

    @torch.no_grad()
    def set_edges(s, edges):
        if isinstance(edges, torch.Tensor):
            e64 = edges.detach().cpu().numpy().astype(np.float64)
        else:
            e64 = np.asarray(edges, dtype=np.float64)
        assert e64.ndim == 1 and len(e64) == s.bins + 1, f"expected {s.bins + 1} edges, got {e64.shape}"
        dev = s.edges.device
        s.edges.copy_(torch.tensor(e64, dtype=torch.float32, device=dev))
        s.bin_a.copy_(torch.tensor(e64[:-1], dtype=torch.float32, device=dev))
        s.bin_b.copy_(torch.tensor(e64[1:], dtype=torch.float32, device=dev))
        s.bin_w.copy_(torch.tensor((e64[1:] - e64[:-1]).astype(np.float32), dtype=torch.float32, device=dev))

    def log_two_piece_probs(s, mu, sigma, skew, log_pi):
        """Compute exact float32 bin log-probabilities (..., K) for two-piece split-scale Student-t mixture."""
        mu_ = mu[..., None]
        sig_L = (sigma * torch.exp(-0.5 * skew))[..., None].clamp(min=1e-6)
        sig_R = (sigma * torch.exp(0.5 * skew))[..., None].clamp(min=1e-6)
        log_wL = (math.log(2.0) - F.softplus(skew))[..., None]
        log_wR = (math.log(2.0) - F.softplus(-skew))[..., None]
        a, b_, w = s.bin_a, s.bin_b, s.bin_w
        left_only = b_ <= mu_
        right_only = a >= mu_
        has_L = ~right_only
        has_R = ~left_only
        x_L = torch.where(left_only, (mu_ - b_).clamp(min=0.0), torch.zeros_like(mu_)) / sig_L
        dx_L_raw = torch.where(left_only, w, (mu_ - a).clamp(min=1e-12)) / sig_L
        dx_L = torch.where(has_L, dx_L_raw.clamp(min=1e-12), torch.ones_like(dx_L_raw))
        x_R = torch.where(right_only, (a - mu_).clamp(min=0.0), torch.zeros_like(mu_)) / sig_R
        dx_R_raw = torch.where(right_only, w, (b_ - mu_).clamp(min=1e-12)) / sig_R
        dx_R = torch.where(has_R, dx_R_raw.clamp(min=1e-12), torch.ones_like(dx_R_raw))
        lp_parts = []
        for fn, arg, j in ((_log_bin_prob_t2, s._s2, 0), (_log_bin_prob_t4, s._two, 1), (_log_bin_prob_norm, None, 2)):
            lpL = log_wL + (fn(x_L, dx_L) if arg is None else fn(x_L, dx_L, arg))
            lpR = log_wR + (fn(x_R, dx_R) if arg is None else fn(x_R, dx_R, arg))
            lp = torch.where(left_only, lpL, torch.where(right_only, lpR, torch.logaddexp(lpL, lpR)))
            lp_parts.append(lp + log_pi[..., j:j + 1])
        return torch.logsumexp(torch.stack(lp_parts, dim=-1), dim=-1)

    def forward(s, x, ec0, ec6, log_band_sigma_q, has_q_band, return_aux=False):
        with torch.autocast(x.device.type, enabled=False):
            xf = x.float()
            B, Q, _ = xf.shape
            comb_all = torch.cat([ec0["comb"], ec6["comb"]], dim=-1)       # (B, Q, 6)
            var_all = torch.cat([ec0["var"], ec6["var"]], dim=-1)          # (B, Q, 6)
            sp2_all = torch.cat([ec0["spread2"], ec6["spread2"]], dim=-1)  # (B, Q, 6)
            present = ec0["present"]                                       # (B, Q)
            has_err_hist = ec0["has_err_hist"] | ec6["has_err_hist"]       # (B, Q)
            is_qframe = (s.frame == "question")
            w_gls = torch.softmax(s.w_gls_mix(xf), dim=-1)
            comb_mix = (w_gls * comb_all).sum(dim=-1)
            var_mix = (w_gls * var_all).sum(dim=-1)
            sp2_mix = (w_gls * sp2_all).sum(dim=-1)
            gate_mu = torch.sigmoid(s.w_gmu(xf)).squeeze(-1)
            gate_mu = gate_mu * (0.0 if is_qframe else present.float())
            delta_mu = s.w_dmu(xf).squeeze(-1)
            mu = (gate_mu * comb_mix + delta_mu).clamp(-1000.0, 1000.0)
            # 3-way masked softmax [p_gls, p_band, p_none]
            l_sc = s.w_scale(xf)
            can_gls = (present & has_err_hist) if not is_qframe else torch.zeros_like(present)
            can_band = has_q_band if not is_qframe else torch.zeros_like(has_q_band)
            l_gls = torch.where(can_gls, l_sc[..., 0], torch.full_like(l_sc[..., 0], float("-inf")))
            l_band = torch.where(can_band, l_sc[..., 1], torch.full_like(l_sc[..., 1], float("-inf")))
            l_none = l_sc[..., 2]
            p_sc = torch.softmax(torch.stack([l_gls, l_band, l_none], dim=-1), dim=-1)
            p_gls, p_band, p_none = p_sc[..., 0], p_sc[..., 1], p_sc[..., 2]
            log_sig_gls = 0.5 * torch.log((var_mix + F.softplus(s.c_spread) * sp2_mix).clamp(min=1e-6))
            delta_ls = s.w_dsig(xf).squeeze(-1)
            log_sigma = (p_gls * log_sig_gls + p_band * log_band_sigma_q + delta_ls).clamp(
                math.log(1e-3), math.log(500.0)
            )
            sigma = torch.exp(log_sigma)
            skew = 1.5 * torch.tanh(s.w_skew(xf).squeeze(-1))
            log_pi = F.log_softmax(s.w_mix(xf), dim=-1)
            if s.grad_checkpoint and s.training and torch.is_grad_enabled():
                log_p_base = torch.utils.checkpoint.checkpoint(
                    s.log_two_piece_probs, mu, sigma, skew, log_pi, use_reentrant=False
                )
            else:
                log_p_base = s.log_two_piece_probs(mu, sigma, skew, log_pi)
            if s.parametric_only:
                logits = log_p_base
            elif s.res_conv_gated:
                res_raw = s.w_res(xf)
                res_in = res_raw.reshape(B * Q, 1, s.bins)
                inv_w = (1.0 / s.bin_w.clamp(min=1e-6))[None, None, :]
                num = s.res_conv(res_in * inv_w)
                den = F.conv1d(F.pad(inv_w, (2, 2), mode="replicate"), s.res_conv.weight.abs()).clamp(min=1e-6)
                res_smooth = (num / den).reshape(B, Q, s.bins)
                res = res_raw + torch.tanh(s.res_conv_gate) * (res_smooth - res_raw)
                logits = log_p_base + res
            else:
                res_raw = s.w_res(xf)
                res = s.res_conv(res_raw.reshape(B * Q, 1, s.bins)).reshape(B, Q, s.bins)
                logits = log_p_base + res
        aux = None
        if return_aux:
            aux = {
                "mu": mu.detach(), "sigma": sigma.detach(), "skew": skew.detach(),
                "p_gls": p_gls.detach(), "p_band": p_band.detach(), "p_none": p_none.detach(),
                "gate_mu": gate_mu.detach(), "pi": torch.exp(log_pi).detach(),
            }
        return logits, aux


class Net(nn.Module):
    def __init__(s, cfg, edges=None):
        super().__init__()
        s.cfg = cfg
        s.arch = cfg.get("arch", "v1")
        d, H = cfg["d"], cfg["heads"]
        assert (d // H) % 4 == 0, "head width must be a multiple of 4 for two-coordinate rotary encoding"
        if s.arch == "v2":
            s._init_v2(cfg, edges)
            return
        s.mode = cfg["evidence"]
        cd = cfg["claim_d"]
        hc = max(2, cd // 32)
        s.pool = ClaimPool(cfg.get("claim_fields", CLAIM_FIELDS), cfg)
        s.kind = nn.Embedding(len(KINDS) + 1, d)
        if s.mode != "off":
            rmode = {"cov": "full"}.get(s.mode, s.mode)
            s.q_in = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cd))
            s.qread = EvidenceAttention(cd, hc, rmode, cfg.get("evidence_softmax", 0.0))
            s.q_out = nn.Linear(cd, d)
        if s.mode == "cov":
            s.ecov = ErrorCovariance(d)
            s.wvec = nn.Parameter(torch.randn(cd) * 0.02)
        s.blocks = nn.ModuleList([Block(d, H) for _ in range(cfg["layers"])])
        s.ln = nn.LayerNorm(d)
        s.head = nn.Linear(d, cfg["bins"])
        s.loss_norm = RunningMean()

    def _init_v2(s, cfg, edges=None):
        d, H, L = int(cfg["d"]), int(cfg["heads"]), int(cfg["layers"])
        cd = int(cfg["claim_d"])
        dh = d // H
        fields = int(cfg.get("claim_fields", CLAIM_FIELDS))
        s.mode = "v2"
        s.mid_layer = L // 2
        s.block_size = min(int(cfg.get("attnres_block_size", 3)), max(1, s.mid_layer))
        diff_heads = int(cfg.get("diff_heads", 2))
        diff_from = int(cfg.get("diff_from_layer", s.mid_layer))
        s.stmt_from = min(int(cfg.get("stmt_from_layer", s.mid_layer)), s.mid_layer)
        d_stmt_cfg = min(int(cfg.get("d_stmt", 256)), d)
        stmt_heads = max(1, d_stmt_cfg // dh)
        d_stmt = stmt_heads * dh
        # V2.1 / ablation toggles (defaults preserve exact V2 behavior & state_dict!)
        s.mid_aux_head = bool(cfg.get("mid_aux_head", False))
        s.ecov_v21 = bool(cfg.get("ecov_v21", False))
        s.stmt_recent_first = bool(cfg.get("stmt_recent_first", False))
        s.learn_band_scale = bool(cfg.get("learn_band_scale", False))
        s.res_conv_gated = bool(cfg.get("res_conv_gated", False))
        s.use_ecov = bool(cfg.get("use_ecov", True))
        s.use_student_t_head = bool(cfg.get("use_student_t_head", True))
        s.use_text_arch = bool(cfg.get("use_text_arch", True))

        s.pool = ClaimPoolV2(fields, cfg)
        s.kind = nn.Embedding(len(KINDS) + 1, d)
        if s.use_ecov:
            s.ecov_l0 = MultiHeadErrorCovV2(d, n_heads=4, contextual=False, ecov_v21=s.ecov_v21)
            s.ecov_l6 = MultiHeadErrorCovV2(d, n_heads=2, contextual=True, dk=min(64, d), ecov_v21=s.ecov_v21)
        else:
            s.ecov_l0 = None
            s.ecov_l6 = None
        s.blocks = nn.ModuleList([
            BlockV2(d, H, l, diff_heads=diff_heads, diff_from_layer=diff_from,
                    swiglu_hidden=cfg.get("swiglu_hidden"))
            for l in range(L)
        ])
        ckpt_mode = _grad_ckpt_mode(cfg.get("grad_checkpoint", False))
        depth_ckpt = (ckpt_mode == "full")
        s.attnres_attn = nn.ModuleList([None if l == 0 else DepthAttnRes(d, grad_checkpoint=depth_ckpt) for l in range(L)])
        s.attnres_ffn = nn.ModuleList([DepthAttnRes(d, grad_checkpoint=depth_ckpt) for _ in range(L)])
        s.attnres_mid = DepthAttnRes(d, grad_checkpoint=depth_ckpt)
        s.attnres_final = DepthAttnRes(d, grad_checkpoint=depth_ckpt)
        s.stmt_attn = nn.ModuleList([
            None if (not s.use_text_arch or l < s.stmt_from) else StmtCrossAttn(d, d_stmt, stmt_heads)
            for l in range(L)
        ])
        s.readout_l6 = ClaimReadoutV2(d, cd)
        s.g_read6 = nn.Parameter(torch.zeros(()))
        s.readout_l12 = ClaimReadoutV2(d, cd)
        s.g_read12 = nn.Parameter(torch.zeros(()))
        if s.learn_band_scale:
            s.log_band_scale = nn.Parameter(torch.tensor(math.log(1.0 / 3.2897), dtype=torch.float32))
        head_ckpt = ckpt_mode in ("selective", "full")
        if s.mid_aux_head:
            s.mid_ln = RMSNorm(d, eps=1e-6)
            if s.use_student_t_head:
                s.mid_head = StudentTResidualHead(
                    d, cfg["bins"], frame=cfg.get("frame", "level"), edges=edges, parametric_only=True,
                    grad_checkpoint=head_ckpt,
                )
            else:
                s.mid_head = nn.Linear(d, int(cfg["bins"]))
        s.ln = RMSNorm(d, eps=1e-6)
        if s.use_student_t_head:
            s.head = StudentTResidualHead(
                d, cfg["bins"], frame=cfg.get("frame", "level"), edges=edges, res_conv_gated=s.res_conv_gated,
                grad_checkpoint=head_ckpt,
            )
        else:
            s.head = nn.Linear(d, int(cfg["bins"]))
        s.loss_norm = RunningMean()
        idx, _ = _memory_names()
        s._v2_idx = idx
        s._v2_fields = fields
        s._prepare_ecov_ctx = _prepare_ecov_ctx

    def set_edges(s, edges):
        if hasattr(s.head, "set_edges"):
            s.head.set_edges(edges)
        if getattr(s, "mid_head", None) is not None and hasattr(s.mid_head, "set_edges"):
            s.mid_head.set_edges(edges)

    def _v2_extract_target_band(s, q_x, q_owner, q_src, q_target, p_iv_mean, B, Q):
        dev = q_x.device
        BQ = B * Q
        idx, fields = s._v2_idx, s._v2_fields
        need = ("type_forecast", "has_band", "lo", "hi")
        if not all(c in idx and idx[c] < fields for c in need) or q_x.shape[0] == 0:
            z = torch.zeros((B, Q), device=dev, dtype=torch.float32)
            if s.learn_band_scale:
                z = z + 0.0 * s.log_band_scale
            return z, torch.zeros((B, Q), device=dev, dtype=torch.bool)
        with torch.autocast(dev.type, enabled=False):
            xf = q_x.float()
            w_band = (xf[:, idx["hi"]] - xf[:, idx["lo"]]).clamp(min=0.0)
            is_tb = (q_target & (xf[:, idx["type_forecast"]] > 0.5) & (xf[:, idx["has_band"]] > 0.5)
                     & (w_band > 1e-4) & (q_src >= 0))
            if s.learn_band_scale:
                band_scale = torch.exp(s.log_band_scale.clamp(-3.0, 2.0))
                band_sig = (w_band * band_scale).clamp(1e-3, 1e3)
            else:
                band_sig = (w_band / 3.2897).clamp(1e-3, 1e3)
            piv_f = p_iv_mean.reshape(BQ, -1)
            w_raw = torch.where(is_tb, piv_f[q_owner, q_src.clamp(min=0)], torch.zeros_like(band_sig))
            w_sum = torch.zeros(BQ, device=dev, dtype=torch.float32)
            w_sum.index_add_(0, q_owner, w_raw)
            use_piv = (w_sum > 1e-12)[q_owner]
            w_eff = torch.where(is_tb, torch.where(use_piv, w_raw, torch.ones_like(w_raw)), torch.zeros_like(w_raw))
            denom = torch.zeros(BQ, device=dev, dtype=torch.float32)
            num = torch.zeros(BQ, device=dev, dtype=torch.float32)
            denom.index_add_(0, q_owner, w_eff)
            num.index_add_(0, q_owner, w_eff * band_sig)
            has_band = denom > 1e-12
            pooled = (num / denom.clamp(min=1e-12)).clamp(1e-3, 1e3)
            log_bs = torch.where(has_band, torch.log(pooled), torch.zeros_like(pooled))
            if s.learn_band_scale:
                log_bs = log_bs + 0.0 * s.log_band_scale
        return log_bs.view(B, Q), has_band.view(B, Q)

    def _v2_read_mask(s, q_x, q_target):
        idx, fields = s._v2_idx, s._v2_fields
        m = q_target.clone()
        for col in ("type_target", "type_last"):
            j = idx.get(col)
            if j is not None and j < fields:
                m = m | (q_x[:, j] > 0.5)
        return m

    def _v2_zero_ecov(s, qv, S):
        B, Q, _ = qv.shape
        dev = qv.device
        z4 = torch.zeros((B, Q, 4), device=dev, dtype=torch.float32)
        z2 = torch.zeros((B, Q, 2), device=dev, dtype=torch.float32)
        zs = torch.zeros((B, Q, S), device=dev, dtype=torch.float32)
        zf = torch.zeros((B, Q), device=dev, dtype=torch.bool)
        ec0 = {
            "feat": torch.zeros_like(qv), "comb": z4, "var": torch.ones_like(z4), "spread2": z4,
            "present": zf, "has_err_hist": zf, "w": torch.zeros((B, Q, 4, S), device=dev, dtype=torch.float32),
        }
        ec6 = {
            "feat": torch.zeros_like(qv), "comb": z2, "var": torch.ones_like(z2), "spread2": z2,
            "present": zf, "has_err_hist": zf, "w": torch.zeros((B, Q, 2, S), device=dev, dtype=torch.float32),
            "w_raw": zs, "w_hub": zs, "b_hub": zs, "p_iv_mean": zs,
        }
        return ec0, ec6

    def _forward_v2(s, b, return_hidden=False, return_v2_aux=False):
        cfg = s.cfg
        B, T = b["mem_kind"].shape
        Q = b["q_mask"].shape[1]
        S = b["q_fc"].shape[2]
        d = cfg["d"]
        L = len(s.blocks)
        dh = d // cfg["heads"]
        dev = b["codes"].device
        mem, qv, (q_h, q_owner, q_src, q_target, q_x), pool_aux = s.pool(b, return_aux=return_v2_aux)
        mem = mem + s.kind(b["mem_kind"]).to(mem.dtype)
        qv = qv + s.kind.weight[QUESTION_KIND].to(qv.dtype)
        ri = b["err_row"]
        bi = torch.arange(B, device=dev)[:, None]
        row_t = b["mem_t_issue"][bi, ri]
        if s.use_ecov:
            ecov_ctx = s._prepare_ecov_ctx(row_t, b["q_issue"], b["err_rmask"],
                                           b["err"], b["err_mask"], b["q_lead"], b["q_fc"], b["q_fc_mask"], b["q_mask"],
                                           need_sort=s.ecov_v21)
            ec0 = s.ecov_l0(qv, mem[bi, ri], row_t, b["q_issue"], b["err_rmask"],
                            b["err"], b["err_mask"], b["q_lead"], b["q_fc"], b["q_fc_mask"], b["q_mask"], ctx=ecov_ctx)
            ec6_stub = None
        else:
            ecov_ctx = None
            ec0, ec6_stub = s._v2_zero_ecov(qv, S)
        qv = qv + ec0["feat"]
        x0 = torch.cat([mem, qv], dim=1)  # (B, T + Q, d)
        tend = b["t_end"].double()[:, None]
        t_is = torch.cat([b["mem_t_issue"], b["q_issue"]], 1).double() - tend
        t_ab = torch.cat([b["mem_t_about"], b["q_about"]], 1).double() - tend
        ang = rope_angles(t_is, t_ab, dh, cfg["rope_min_minutes"], cfg["rope_max_days"], cfg["rope2"])
        cos, sin = torch.cos(ang).float(), torch.sin(ang).float()
        N = T + Q
        # Precompute deterministic zero-sync StmtCrossAttn gather & RoPE slices once (skipped when use_text_arch=False)
        if s.use_text_arch:
            M_s = max(1, min(T, int(cfg.get("n_statement", 256))))
            is_stmt = (b["mem_kind"] == KINDS["statement"]) & b["mem_mask"]
            pos_t = torch.arange(T, device=dev, dtype=torch.int32)[None, :]
            if s.stmt_recent_first:
                score = is_stmt.to(torch.int32) * (T + 1) + pos_t
            else:
                score = is_stmt.to(torch.int32) * (T + 1) - pos_t
            _, stmt_idx = score.topk(M_s, dim=1, sorted=True)
            stmt_valid = is_stmt.gather(1, stmt_idx)
            stmt_t_is = b["mem_t_issue"].double().gather(1, stmt_idx)
            stmt_vis = stmt_valid[:, None, :] & (stmt_t_is[:, None, :] <= b["q_issue"].double()[:, :, None])
            stmt_any = stmt_vis.any(dim=-1, keepdim=True)
            stmt_safe = (stmt_vis | ~stmt_any)[:, None, :, :]
            cos_q, sin_q = cos[:, :, T:N], sin[:, :, T:N]
            idx_rope = stmt_idx[..., None].expand(B, M_s, dh // 2)
            cos_s = cos[:, 0, :T].gather(1, idx_rope)[:, None]
            sin_s = sin[:, 0, :T].gather(1, idx_rope)[:, None]
            idx_d = stmt_idx[..., None].expand(B, M_s, d)
        # Body attention mask & padding
        if ATTN_IMPL == "flex" and x0.is_cuda:
            n_pad = _flex_pad_len(N)
            mask = flex_block_mask(b, n_pad)
            v_0 = F.pad(x0, (0, 0, 0, n_pad - N))
            cos_b = F.pad(cos, (0, 0, 0, n_pad - N), value=1.0)
            sin_b = F.pad(sin, (0, 0, 0, n_pad - N))
        else:
            n_pad = N
            mask = attention_mask(b)
            v_0 = x0
            cos_b, sin_b = cos, sin
        read_mask = s._v2_read_mask(q_x, q_target)
        # Block AttnRes loop
        blocks_done = [v_0]
        b_cur = None
        v0 = None
        ec6 = None
        log_band_sig = has_q_band = None
        mid_logits = None
        ckpt_mode = _grad_ckpt_mode(cfg.get("grad_checkpoint", False))
        active_grad = s.training and torch.is_grad_enabled()
        ckpt_attn = active_grad and (ckpt_mode == "full")
        ckpt_ffn = active_grad and (ckpt_mode in ("selective", "full"))
        need_mid = active_grad and float(cfg.get("mid_loss_weight", 0.0)) > 0.0
        for l, blk in enumerate(s.blocks):
            if l == 0:
                h_attn = blocks_done[0]
            else:
                states = blocks_done if b_cur is None else blocks_done + [b_cur]
                h_attn = s.attnres_attn[l](states)
            if ckpt_attn:
                d_attn, v0 = torch.utils.checkpoint.checkpoint(
                    blk.attn_delta, h_attn, mask, cos_b, sin_b, v0, use_reentrant=False
                )
            else:
                d_attn, v0 = blk.attn_delta(h_attn, mask, cos_b, sin_b, v0)
            b_cur = d_attn if b_cur is None else (b_cur + d_attn)
            if s.stmt_attn[l] is not None:
                h_post = h_attn + d_attn
                x_stmt = h_post[:, :T].gather(1, idx_d)
                d_stmt = s.stmt_attn[l](h_post[:, T:N], x_stmt, stmt_safe, stmt_any, cos_q, sin_q, cos_s, sin_s)
                if n_pad > N:
                    b_cur = torch.cat([b_cur[:, :T], b_cur[:, T:N] + d_stmt, b_cur[:, N:]], dim=1)
                else:
                    b_cur = torch.cat([b_cur[:, :T], b_cur[:, T:N] + d_stmt], dim=1)
            h_ffn = s.attnres_ffn[l](blocks_done + [b_cur])
            if ckpt_ffn:
                d_ffn = torch.utils.checkpoint.checkpoint(blk.ffn_delta, h_ffn, use_reentrant=False)
            else:
                d_ffn = blk.ffn_delta(h_ffn)
            b_cur = b_cur + d_ffn
            if (l + 1) % s.block_size == 0 or (l + 1) == s.mid_layer or l == L - 1:
                blocks_done.append(b_cur)
                b_cur = None
            if (l + 1) == s.mid_layer:
                h_6 = s.attnres_mid(blocks_done)[:, :N]
                if s.use_ecov:
                    ec6 = s.ecov_l6(h_6[:, T:], h_6[bi, ri], row_t, b["q_issue"], b["err_rmask"],
                                    b["err"], b["err_mask"], b["q_lead"], b["q_fc"], b["q_fc_mask"], b["q_mask"], ctx=ecov_ctx)
                else:
                    ec6 = ec6_stub
                r6 = s.readout_l6(h_6[:, T:], q_h, q_owner, q_src, read_mask,
                                  ec6["w_raw"], ec6["w_hub"], ec6["b_hub"], b["q_fc_mask"] & b["q_mask"][..., None])
                mid_add = ec6["feat"] + torch.tanh(s.g_read6).to(h_6.dtype) * r6
                v_last = blocks_done[-1]
                if n_pad > N:
                    blocks_done[-1] = torch.cat([v_last[:, :T], v_last[:, T:N] + mid_add, v_last[:, N:]], dim=1)
                else:
                    blocks_done[-1] = torch.cat([v_last[:, :T], v_last[:, T:N] + mid_add], dim=1)
                log_band_sig, has_q_band = s._v2_extract_target_band(
                    q_x, q_owner, q_src, q_target, ec6["p_iv_mean"], B, Q
                )
                if need_mid:
                    q_mid = h_6[:, T:] + mid_add
                    if s.mid_aux_head:
                        hq_mid = s.mid_ln(q_mid)
                        if s.use_student_t_head:
                            mid_logits, _ = s.mid_head(hq_mid, ec0, ec6, log_band_sig, has_q_band, return_aux=False)
                        else:
                            mid_logits = s.mid_head(hq_mid)
                    else:
                        hq_mid = s.ln(q_mid)
                        if s.use_student_t_head:
                            mid_logits, _ = s.head(hq_mid, ec0, ec6, log_band_sig, has_q_band, return_aux=False)
                        else:
                            mid_logits = s.head(hq_mid)
        h_final = s.attnres_final(blocks_done)[:, :N]
        r12 = s.readout_l12(h_final[:, T:], q_h, q_owner, q_src, read_mask,
                            ec6["w_raw"], ec6["w_hub"], ec6["b_hub"], b["q_fc_mask"] & b["q_mask"][..., None])
        hq = s.ln(h_final[:, T:] + torch.tanh(s.g_read12).to(h_final.dtype) * r12)
        if s.use_student_t_head:
            logits, head_aux = s.head(hq, ec0, ec6, log_band_sig, has_q_band, return_aux=return_v2_aux)
        else:
            logits = s.head(hq)
            if s.learn_band_scale:
                logits = logits + 0.0 * s.log_band_scale
            head_aux = None
        if active_grad and not need_mid and s.mid_aux_head:
            # Keep DDP (find_unused_parameters=False) safe when mid_loss_weight == 0 during training; zero eval overhead.
            z_mid = sum(p.sum() for p in s.mid_ln.parameters()) + sum(p.sum() for p in s.mid_head.parameters())
            logits = logits + (0.0 * z_mid).to(logits.dtype)
        aux = {"mid_logits": mid_logits} if mid_logits is not None else None
        out = {"logits": logits, "aux": aux}
        if return_hidden:
            out["hidden"] = h_final[:, :T]
        if return_v2_aux:
            v2_aux = {
                "claim_pool": pool_aux,
                "stmt_gates": [float(torch.tanh(m.g_stmt).detach()) for m in s.stmt_attn if m is not None],
                "readout_gates": {"l6": float(torch.tanh(s.g_read6).detach()),
                                  "l12": float(torch.tanh(s.g_read12).detach())},
                "head": head_aux,
            }
            if s.use_ecov:
                v2_aux["ecov_l0"] = {
                    "w": ec0["w"].detach(), "comb": ec0["comb"].detach(), "var": ec0["var"].detach(),
                    "kappa_0": torch.exp(s.ecov_l0.log_kappa_0).detach(),
                    "kappa_r": torch.exp(s.ecov_l0.log_kappa_r).detach(),
                }
                v2_aux["ecov_l6"] = {
                    "w": ec6["w"].detach(), "comb": ec6["comb"].detach(), "var": ec6["var"].detach(),
                    "kappa_0": torch.exp(s.ecov_l6.log_kappa_0).detach(),
                    "kappa_r": torch.exp(s.ecov_l6.log_kappa_r).detach(),
                }
            out["v2_aux"] = v2_aux
        return out

    def _source_kernel(s, states, src, tmask, S):
        """Feature-based noise kernel between sources from the target claims' noise projections (mean per source,
        renormalised, averaged over solve heads); per-source mean diagonal. Returns (N, S, S) kernel with diagonal,
        (N, S, S) correlation without it, (N, S) presence."""
        n, dg = s.qread.noise_features(states)  # (N, K, Hs, dh), (N, K, Hs)
        oh = F.one_hot(src.clamp(min=0), S).float() * (tmask & (src >= 0))[..., None].float()  # (N, K, S)
        cnt = oh.sum(1)  # (N, S)
        ns = F.normalize(torch.einsum("nks,nkhd->nshd", oh, n), dim=-1)
        corr = torch.einsum("nshd,nthd->nst", ns, ns) / n.shape[2]
        dgs = torch.einsum("nks,nkh->ns", oh, dg) / (cnt.clamp(min=1) * dg.shape[2])
        pres = cnt > 0
        return corr + torch.diag_embed(torch.where(pres, dgs + JITTER, torch.ones_like(dgs))), corr, pres

    def pool_tokens(s, b):
        """ClaimPool over every bucket: memory token vectors (B, T, d) with kind embeddings, question vectors
        (B*Q, d), and the question buckets with their claim states (for the target read)."""
        B, T = b["mem_kind"].shape
        Q = b["q_mask"].shape[1]
        d = s.cfg["d"]
        codes = b["codes"]
        dt = next(s.parameters()).dtype
        slots, vals = [], []
        for bk in b["mem_buckets"]:
            p, _ = s.pool(bk["x"].to(dt), codes[bk["code"]].to(dt), bk["mask"])
            slots.append(bk["slot"])
            vals.append(p)
        mem = torch.zeros(B * T, d, device=codes.device, dtype=vals[0].dtype).index_copy(0, torch.cat(slots), torch.cat(vals))
        mem = mem.view(B, T, d) + s.kind(b["mem_kind"]).to(mem.dtype)
        qst, slots, vals = [], [], []
        for bk in b["q_buckets"]:
            p, h = s.pool(bk["x"].to(dt), codes[bk["code"]].to(dt), bk["mask"])
            slots.append(bk["slot"])
            vals.append(p)
            qst.append((bk, h))
        qv = torch.zeros(B * Q, d, device=codes.device, dtype=vals[0].dtype).index_copy(0, torch.cat(slots), torch.cat(vals))
        qv = qv + s.kind.weight[QUESTION_KIND].to(qv.dtype)
        return mem, qv, qst

    def forward(s, b, return_hidden=False, return_v2_aux=False):
        if s.arch == "v2":
            return s._forward_v2(b, return_hidden=return_hidden, return_v2_aux=return_v2_aux)
        cfg = s.cfg
        B, T = b["mem_kind"].shape
        Q = b["q_mask"].shape[1]
        S = b["q_fc"].shape[2]
        d = cfg["d"]
        mem, qv, qst = s.pool_tokens(b)
        aux = None
        if s.mode in ("full", "cov"):
            Kf = torch.eye(S, device=qv.device).expand(B * Q, S, S).clone()
            corr = torch.zeros(B * Q, S, S, device=qv.device)
            pres = torch.zeros(B * Q, S, dtype=torch.bool, device=qv.device)
            for bk, h in qst:
                k_, c_, p_ = s._source_kernel(h, bk["src"], bk["mask"] & bk["target"], S)
                Kf = Kf.index_copy(0, bk["slot"], k_)
                corr = corr.index_copy(0, bk["slot"], c_)
                pres = pres.index_copy(0, bk["slot"], p_)
            pm = (pres[:, :, None] & pres[:, None, :]).view(B, Q, S, S)
            aux = {"corr": corr.view(B, Q, S, S), "mask": pm & b["q_mask"][:, :, None, None]}
        wsrc = None
        if s.mode == "cov":
            ri = b["err_row"]
            bi = torch.arange(B, device=ri.device)[:, None]
            ec = s.ecov(qv.view(B, Q, d), mem[bi, ri], b["mem_t_issue"][bi, ri], b["q_issue"], b["err_rmask"],
                        b["err"], b["err_mask"], b["q_lead"], Kf.view(B, Q, S, S), b["q_fc"],
                        b["q_fc_mask"] & b["q_mask"][..., None])
            qv = qv + ec["feat"].reshape(B * Q, d)
            wsrc = ec["w"].reshape(B * Q, S)
            aux["ecov"] = ec
        if s.mode != "off":
            slots, vals = [], []
            for bk, h in qst:
                tm = bk["mask"] & bk["target"]
                if wsrc is not None:
                    ws = wsrc[bk["slot"]].gather(1, bk["src"].clamp(min=0)) * (bk["src"] >= 0)
                    h = h + (ws * tm)[..., None].to(h.dtype) * s.wvec.to(h.dtype)
                o, _ = s.qread(s.q_in(qv[bk["slot"]])[:, None], h, tm)
                slots.append(bk["slot"])
                vals.append(s.q_out(o[:, 0]))
            qv = qv + torch.zeros_like(qv).index_copy(0, torch.cat(slots), torch.cat(vals).to(qv.dtype))
        x = torch.cat([mem, qv.view(B, Q, d)], 1)
        tend = b["t_end"].double()[:, None]
        t_is = torch.cat([b["mem_t_issue"], b["q_issue"]], 1).double() - tend
        t_ab = torch.cat([b["mem_t_about"], b["q_about"]], 1).double() - tend
        ang = rope_angles(t_is, t_ab, d // cfg["heads"], cfg["rope_min_minutes"], cfg["rope_max_days"], cfg["rope2"])
        cos, sin = torch.cos(ang).float(), torch.sin(ang).float()
        N = T + Q
        if ATTN_IMPL == "flex" and x.is_cuda:
            n_pad = _flex_pad_len(N)
            mask = flex_block_mask(b, n_pad)
            x = F.pad(x, (0, 0, 0, n_pad - N))
            cos = F.pad(cos, (0, 0, 0, n_pad - N), value=1.0)
            sin = F.pad(sin, (0, 0, 0, n_pad - N))
        else:
            mask = attention_mask(b)
        for blk in s.blocks:
            x = blk(x, mask, cos, sin)
        x = x[:, :N]
        out = {"logits": s.head(s.ln(x[:, T:])), "aux": aux}
        if return_hidden:
            out["hidden"] = x[:, :T]
        return out


_NO_DECAY_NAMES = {"kind", "query", "absent", "w_depth", "target_emb"}
_GATE_LINEAR_NAMES = {"wg", "w_gmu", "w_dmu", "w_scale", "w_dsig", "w_skew", "w_mix", "w_gls_mix"}


def _linear_weight_ids(net):
    return {id(m.weight) for m in net.modules() if isinstance(m, nn.Linear)}


def _should_decay(name, p, lin_ids):
    if p.ndim != 2 or id(p) not in lin_ids:
        return False
    parts = set(name.split("."))
    if parts & _NO_DECAY_NAMES or parts & _GATE_LINEAR_NAMES:
        return False
    return True


def param_groups(net, wd=0.01):
    """2 AdamW param groups: weight_decay=wd ONLY for 2D linear weight matrices excluding embeddings (kind),
    1D/conv kernels, gates, scalars, query/absent/depth/target_emb tensors."""
    lin_ids = _linear_weight_ids(net)
    decay, no_decay = [], []
    for name, p in net.named_parameters():
        if _should_decay(name, p, lin_ids):
            decay.append(p)
        else:
            no_decay.append(p)
    assert len(decay) + len(no_decay) == len(list(net.parameters()))
    return [{"params": decay, "weight_decay": float(wd)},
            {"params": no_decay, "weight_decay": 0.0}]


def muon_param_groups(net, wd=0.01):
    """Partition net.parameters() into (muon_params, adam_groups):
    muon_params: ONLY internal 2D linear projection matrices (ndim==2, both dims >= 32, NOT input inp first layer,
    NOT head output projections, NOT kind embedding, NOT query/absent/w_depth/gates).
    adam_groups: [decay_group, no_decay_group] covering all remaining parameters (disjoint & exhaustive)."""
    lin_ids = _linear_weight_ids(net)
    muon_params, adam_decay, adam_no_decay = [], [], []
    seen = set()
    for name, p in net.named_parameters():
        assert id(p) not in seen
        seen.add(id(p))
        parts = set(name.split("."))
        is_first_inp = name.startswith("pool.inp.0.")
        is_head = name.startswith("head.") or name.startswith("mid_head.")
        is_internal_lin = (
            p.ndim == 2 and id(p) in lin_ids
            and p.shape[0] >= 32 and p.shape[1] >= 32
            and not is_first_inp and not is_head
            and not (parts & _NO_DECAY_NAMES)
            and not (parts & _GATE_LINEAR_NAMES)
        )
        if is_internal_lin:
            muon_params.append(p)
        elif _should_decay(name, p, lin_ids):
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)
    total = len(list(net.parameters()))
    assert len(muon_params) + len(adam_decay) + len(adam_no_decay) == total
    return muon_params, [{"params": adam_decay, "weight_decay": float(wd)},
                         {"params": adam_no_decay, "weight_decay": 0.0}]


def noise_target(b):
    """The noise target (B, Q, S, S), NaN where unknown: q_err_corr, per question (Task 14 fix round 1), else
    err_corr gathered at each question's lead class."""
    if "q_err_corr" in b:
        return b["q_err_corr"]
    if "err_corr" not in b:
        return None
    ec = b["err_corr"].permute(0, 3, 1, 2)  # (B, Lc, S, S)
    bi = torch.arange(ec.shape[0], device=ec.device)[:, None]
    return ec[bi, b["q_lead"]]


def n_params(net):
    return sum(p.numel() for p in net.parameters())


# ================================================================ loss

class RunningMean(nn.Module):
    """Running means of the raw loss terms nll, crps, noise (buffers, so they are checkpointed and broadcast by DDP);
    a plain mean over the first 100 updates, then momentum 0.99. Under torch.distributed every rank all-reduces the
    same fixed-length vector [nll, crps, noise or 0, has_noise, 1], whether or not its batch had a noise target."""

    def __init__(s, momentum=0.99):
        super().__init__()
        s.momentum = momentum
        s.register_buffer("mean", torch.ones(3))
        s.register_buffer("count", torch.zeros(3, dtype=torch.long))

    @torch.no_grad()
    def update(s, nll, crps, noise=None):
        """No host sync: the conditions are tensors (a noise that is None or not finite counts as absent)."""
        dev = s.mean.device
        if noise is None:
            nv, has = torch.zeros((), device=dev), torch.zeros((), device=dev)
        else:
            nv = noise.detach().float().to(dev)
            has = torch.isfinite(nv).float()
            nv = torch.where(has > 0, nv, torch.zeros_like(nv))
        v = torch.stack([nll.detach().float().to(dev), crps.detach().float().to(dev), nv, has,
                         torch.ones((), device=dev)])
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(v)
        vals = torch.stack([v[0] / v[4], v[1] / v[4], v[2] / v[3].clamp(min=1)])
        live = torch.isfinite(vals) & torch.stack([vals[0] > 0,
                                                   torch.ones((), dtype=torch.bool, device=dev), v[3] > 0])
        c = s.count.float()
        a = torch.where(c < 100, 1.0 / (c + 1), torch.full_like(c, 1 - s.momentum))
        s.mean.copy_(torch.where(live, (1 - a) * s.mean + a * torch.nan_to_num(vals), s.mean))
        s.count.add_(live.long())


def smoothed_targets(z, edges, smooth):
    """(N,) values -> (N, K) target bin probabilities: a Gaussian of sd `smooth` times the width of the value's bin
    (HL-Gaussian, eventpfn6.hl_loss with 0.75 -> smooth), integrated over the bins."""
    K = edges.shape[0] - 1
    zc = z.clamp(edges[0], edges[-1])
    j = (torch.searchsorted(edges, zc.contiguous()) - 1).clamp(0, K - 1)
    sig = (smooth * (edges[j + 1] - edges[j])).clamp(min=1e-6)[:, None]
    cdf = 0.5 * (1 + torch.erf((edges[None, :] - zc[:, None]) / (sig * math.sqrt(2))))
    p = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0)
    return p / p.sum(1, keepdim=True).clamp(min=1e-12)


def bar_median(P, edges):
    """(N,) median of the bar distributions P (N, K): linear inside the bar where the CDF crosses 0.5."""
    c1 = torch.cumsum(P, 1)
    c1 = c1 / c1[:, -1:].clamp(min=1e-12)
    j = torch.searchsorted(c1, torch.full_like(c1[:, :1], 0.5)).clamp(max=P.shape[1] - 1)[:, 0]
    c0 = torch.where(j > 0, c1.gather(1, (j - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(j, dtype=c1.dtype))
    pj = P.gather(1, j[:, None])[:, 0] / c1[:, -1].clamp(min=1e-12)
    a, w = edges[j], edges[j + 1] - edges[j]
    return a + w * ((0.5 - c0) / pj.clamp(min=1e-12)).clamp(0.0, 1.0)


def crps_bars(P, edges, y):
    """Exact CRPS of the bar distribution P (N, K) at y (N,), torch and differentiable in P
    (the formula of eventpfn_direct.crps_bar)."""
    a_, b_ = edges[:-1], edges[1:]
    w = b_ - a_
    c1 = torch.cumsum(P, 1)
    c1 = c1 / c1[:, -1:].clamp(min=1e-12)
    c0 = torch.cat([torch.zeros_like(c1[:, :1]), c1[:, :-1]], 1)
    yy = y[:, None]
    left = w * (c0 ** 2 + c0 * c1 + c1 ** 2) / 3
    right = w * ((1 - c0) ** 2 + (1 - c0) * (1 - c1) + (1 - c1) ** 2) / 3
    yc = torch.minimum(torch.maximum(yy, a_), b_)
    fy = c0 + (c1 - c0) * (yc - a_) / w
    split = ((yc - a_) * (c0 ** 2 + c0 * fy + fy ** 2) / 3
             + (b_ - yc) * ((1 - fy) ** 2 + (1 - fy) * (1 - c1) + (1 - c1) ** 2) / 3)
    v = torch.where(b_ <= yy, left, torch.where(a_ >= yy, right, split)).sum(1)
    return v + (y - edges[-1]).clamp(min=0) + (edges[0] - y).clamp(min=0)


def tw_crps_bars(P, edges, y, bound):
    """Exact threshold-weighted CRPS of the bar distribution P (N, K) at y (N,) on [-B, B], B = float(bound) > 0:
    int_{-B}^{B} (F(x) - 1{y <= x})^2 dx. Indicator-weighted twCRPS is proper (not strictly proper) per Gneiting &
    Ranjan (2011), since distributions agreeing on [-B, B] with equal tail mass outside [-B, B] tie; only the
    combined density_nll + tw_crps loss is strictly proper on the bin partition. Equivalent to clamping both the
    forecast distribution and target to [-B, B], with exact linear CDF interpolation on bins straddling +-B."""
    B = float(bound)
    a_, b_ = edges[:-1], edges[1:]
    w = (b_ - a_).clamp(min=1e-12)
    c1 = torch.cumsum(P, 1)
    c1 = c1 / c1[:, -1:].clamp(min=1e-12)
    c0 = torch.cat([torch.zeros_like(c1[:, :1]), c1[:, :-1]], 1)
    ta = a_.clamp(-B, B)
    tb = b_.clamp(-B, B)
    tw = tb - ta
    tc0 = c0 + (c1 - c0) * ((ta - a_) / w)
    tc1 = c0 + (c1 - c0) * ((tb - a_) / w)
    yc_y = y.clamp(-B, B)
    yy = yc_y[:, None]
    left = tw * (tc0 ** 2 + tc0 * tc1 + tc1 ** 2) / 3
    right = tw * ((1 - tc0) ** 2 + (1 - tc0) * (1 - tc1) + (1 - tc1) ** 2) / 3
    ym = torch.minimum(torch.maximum(yy, ta), tb)
    fy = tc0 + (tc1 - tc0) * ((ym - ta) / tw.clamp(min=1e-12))
    split = ((ym - ta) * (tc0 ** 2 + tc0 * fy + fy ** 2) / 3
             + (tb - ym) * ((1 - fy) ** 2 + (1 - fy) * (1 - tc1) + (1 - tc1) ** 2) / 3)
    in_bin = torch.where(tb <= yy, left, torch.where(ta >= yy, right, split))
    v = torch.where(tw > 0, in_bin, torch.zeros_like(in_bin)).sum(1)
    lo_e, hi_e = edges[0].clamp(-B, B), edges[-1].clamp(-B, B)
    return v + (yc_y - hi_e).clamp(min=0) + (lo_e - yc_y).clamp(min=0)


SPLIT_BUCKETS = ("|z|<=10", "10<|z|<=100", "|z|>100")


def crps_split(logits, z, zmask, edges, bounds=(10.0, 100.0)):
    """Analysis: the exact CRPS of each target value against the bars, summed by |target| bucket (SPLIT_BUCKETS).
    Returns (3, 2) float64: CRPS sum and count per bucket."""
    with torch.autocast(logits.device.type, enabled=False):
        K = logits.shape[-1]
        P = torch.softmax(logits.reshape(-1, K).float(), -1)
        M = z.shape[-1]
        zz, zm = z.reshape(-1, M).float(), zmask.reshape(-1, M)
        e = torch.as_tensor(edges, dtype=torch.float32, device=P.device)
        bd = torch.tensor(bounds, dtype=torch.float32, device=P.device)
        out = torch.zeros(len(bounds) + 1, 2, dtype=torch.float64, device=P.device)
        for m in range(M):
            v = zm[:, m]
            y = torch.where(v, zz[:, m], torch.zeros_like(zz[:, m]))
            c = crps_bars(P, e, y).double() * v
            j = torch.bucketize(y.abs(), bd)  # 0: <= 10, 1: (10, 100], 2: > 100
            out[:, 0].index_add_(0, j, c)
            out[:, 1].index_add_(0, j, v.double())
        return out


def loss(logits, z, zmask, edges, cfg, noise_target=None, aux=None, running=None):
    """logits (..., K), z and zmask (..., M). Returns (total, parts): parts holds the raw terms ("nll": log loss
    against the mean of the smoothed one-hot targets over the M values; "crps": mean exact CRPS on the bars over the
    M values; "noise": mean squared error of the noise kernel's correlation against `noise_target` over valid
    off-diagonal pairs, when both are given). The total divides nll and crps by their running means (`running`, a
    RunningMean, updated here in training mode; raw when None) and weights them by cfg["loss"]."""
    w = cfg["loss"]
    with torch.autocast(logits.device.type, enabled=False):
        K = logits.shape[-1]
        lg = logits.reshape(-1, K).float()
        M = z.shape[-1]
        zz = z.reshape(-1, M).float()
        zm = zmask.reshape(-1, M)
        e = torch.as_tensor(edges, dtype=torch.float32, device=lg.device)
        # every row is computed and rows without a target are weighted 0 (no boolean indexing: its size would need
        # a device-to-host sync in every micro-batch); masked values are set to 0 first, so nothing non-finite
        # reaches the gradient through a zero weight
        rows = zm.any(1)
        zm = zm.float()
        zz = torch.where(zm > 0, zz, torch.zeros_like(zz))
        nz = zm.sum(1).clamp(min=1)
        logp = torch.log_softmax(lg, -1)
        density_nll = bool(cfg.get("density_nll", False))
        fixed_weights = bool(cfg.get("fixed_loss_weights", False))
        tw_bound = cfg.get("tw_crps_bound")
        w_crps = float(w.get("crps", 1.0))
        need_crps = (w_crps != 0.0)
        tgt = None if density_nll else torch.zeros_like(lg)
        nll_acc = torch.zeros(lg.shape[0], device=lg.device) if density_nll else None
        crps = torch.zeros(lg.shape[0], device=lg.device) if need_crps else None
        P = torch.exp(logp) if need_crps else None
        cap = cfg.get("crps_cap") if (need_crps and not tw_bound) else None  # tw_crps_bound supersedes outcome-dependent crps_cap
        med = bar_median(P.detach(), e) if cap else None
        for m in range(M):
            if density_nll:
                zc = zz[:, m].clamp(e[0], e[-1])
                j = (torch.searchsorted(e, zc.contiguous(), right=True) - 1).clamp(0, K - 1)
                w_j = (e[j + 1] - e[j]).clamp(min=1e-12)
                nll_m = -logp.gather(1, j[:, None])[:, 0] + torch.log(w_j)
                nll_acc = nll_acc + nll_m * zm[:, m]
            else:
                tgt = tgt + smoothed_targets(zz[:, m], e, cfg["smooth"]) * zm[:, m:m + 1]
            if need_crps:
                c_m = tw_crps_bars(P, e, zz[:, m], tw_bound) if tw_bound else crps_bars(P, e, zz[:, m])
                if cap:  # beyond |z - median| = cap the value's CRPS is scaled by cap / |z - median| (weight detached):
                    # bounded near cap, as a Huber loss bounds its slope; nll is unchanged
                    c_m = c_m * (float(cap) / (zz[:, m] - med).abs().clamp(min=1e-12)).clamp(max=1.0).detach()
                crps = crps + c_m * zm[:, m]
        rw = rows.float()
        nr = rw.sum().clamp(min=1)
        if density_nll:
            nll = torch.where(rows, nll_acc / nz, torch.zeros_like(nz)).sum() / nr
        else:
            tgt = tgt / nz[:, None]
            nll = torch.where(rows, -(tgt * logp).sum(1), torch.zeros_like(nz)).sum() / nr
        crps = (torch.where(rows, crps / nz, torch.zeros_like(nz)).sum() / nr) if need_crps else torch.zeros((), device=lg.device)
        parts = {"nll": nll, "crps": crps}
        noise = noise_seen = None
        if noise_target is not None and aux is not None and "corr" in aux:
            c, msk = aux["corr"].float(), aux["mask"]
            S = c.shape[-1]
            off = ~torch.eye(S, dtype=torch.bool, device=c.device)
            valid = msk & off & torch.isfinite(noise_target)
            diff = (c - torch.nan_to_num(noise_target.float())) ** 2
            nv = valid.sum()
            noise = (diff * valid).sum() / nv.clamp(min=1)
            parts["noise"] = noise
            noise_seen = noise if bool(nv > 0) else None
        if running is not None and not (density_nll or fixed_weights):
            if running.training and torch.is_grad_enabled():
                running.update(nll, crps, noise_seen)
            mn = running.mean.clamp(min=1e-6)
            total = w.get("nll", 1.0) * nll / mn[0] + w_crps * crps / mn[1]
        else:
            total = w.get("nll", 1.0) * nll + w_crps * crps
        if noise is not None and w.get("noise", 0.0):
            total = total + w["noise"] * noise
        mid_w = float(cfg.get("mid_loss_weight", 0.0))
        if aux is not None and "mid_logits" in aux and mid_w > 0.0:
            mid_total, _ = loss(aux["mid_logits"], z, zmask, edges, cfg, noise_target=None, aux=None, running=None)
            parts["mid"] = mid_total
            total = total + mid_w * mid_total
    return total, parts
