"""Model loading, bitemporal claim set construction, pass sampling, frozen-weight inference, and source removal."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from eventpfn import derived as DV
from eventpfn import claims as LG
from eventpfn import memory as MM
from eventpfn import model as Mo
from eventpfn import optim as OP
from eventpfn import panel as PN
from eventpfn import scoring as SC

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "configs" / "model_v2.json"
DEFAULT_MANIFEST = ROOT / "configs" / "prior10.json"
DEFAULT_BINS = ROOT / "artifacts" / "bins_v10_4096.npy"
DEFAULT_CLAMP = ROOT / "artifacts" / "clamp_v10.npy"

DERIVED_SET = ("last", "drift")


def default_bins(path=None):
    return np.asarray(np.load(path or DEFAULT_BINS), np.float64)


def load_clamp(path=None):
    p = Path(path) if path else DEFAULT_CLAMP
    return np.asarray(np.load(p), np.float32)


def fixed_codes(dataset, names, seed=0, dim=Mo.CODE_DIM):
    """Fixed 16-d unit source codes hashed via BLAKE2b (used for fine-tuning/refitting)."""
    out = {}
    for nm in names:
        h = hashlib.blake2b(f"{dataset}\0{nm}\0{int(seed)}".encode(), digest_size=8).digest()
        v = np.random.default_rng(int.from_bytes(h, "little")).standard_normal(dim)
        out[nm] = (v / np.linalg.norm(v)).astype(np.float32)
    return out


# ---------------------------------------------------------------- source operations & pass building

def source_ids(L, names):
    """Source indices for `names` (source name, int index, or group: 'text', 'derived', 'bg', 'bases')."""
    S = L.sources
    have = {n: i for i, n in enumerate(S.name)}
    out = []
    for n in ([names] if isinstance(names, (str, int, np.integer)) else list(names or [])):
        if isinstance(n, (int, np.integer)):
            out.append(int(n))
        elif n == "text":
            out += [i for i in range(len(S)) if not S.is_truth[i] and not S.numeric[i] and not S.derived[i]]
        elif n == "derived":
            out += [i for i, nm in enumerate(S.name) if S.derived[i] and (nm in DERIVED_SET or nm.startswith(("bg:", "ar(")))]
        elif n == "bg":
            out += [i for i, nm in enumerate(S.name) if S.derived[i] and nm.startswith("bg:")]
        elif n == "bases":
            out += [i for i in range(len(S)) if S.numeric[i] and not S.derived[i] and not S.is_truth[i] and S.qty[i] == 0]
        elif n in have:
            out.append(have[n])
        else:
            raise KeyError(f"no source {n!r} in claim set (sources: {S.name})")
    if any(S.is_truth[i] for i in out):
        raise ValueError("the target series itself cannot be removed")
    return sorted(set(out))


def draw_drop(rng, L, p, drop_all_bases_p=0.0):
    """Draw non-truth sources to drop independently with probability `p`, plus optional all-base dropout."""
    S = L.sources
    u = rng.random(len(S))
    drop = [i for i in range(len(S)) if not S.is_truth[i] and u[i] < p]
    if drop_all_bases_p and float(drop_all_bases_p) > 0.0 and rng.random() < float(drop_all_bases_p):
        bases = [i for i in range(len(S)) if S.numeric[i] and not S.is_truth[i] and not S.derived[i]]
        drop = sorted(set(drop) | set(bases))
    return drop


def without_drawn(L, drop):
    """Remove `drop` via claims.without(keep_dropped=True), rebuilding surviving multi-parent derived sources."""
    Lp = LG.without(L, drop, keep_dropped=True)
    left = {L.sources.name[i] for i in drop} & set(Lp.sources.name)
    assert not left, f"dropped sources came back: {sorted(left)}"
    return Lp


def remove(L, names):
    ids = source_ids(L, names)
    return without_drawn(L, ids) if ids else L


def strip_derived(L):
    ids = [i for i in range(len(L.sources)) if L.sources.derived[i]]
    if ids:
        L = LG.without(L, ids, rederive=lambda x: x, keep_dropped=False)
    meta = {k: v for k, v in L.meta.items() if k != "derived_made"}
    return LG.ClaimSet(L.claims, L.sources, L.tday, L.step, L.truth, meta)


def add_forecasts(L, name, loc, issued=None, lo=None, hi=None, lclass=None, a1=None, rows=None):
    """Add one external numeric forecast source to a claim set and recompute outcomes."""
    loc = np.asarray(loc, float)
    rows = np.arange(len(loc)) if rows is None else np.asarray(rows, np.int64)
    a1 = rows + 1 if a1 is None else np.asarray(a1, np.int64)
    iss = rows.astype(float) if issued is None else np.where(np.isfinite(issued), np.asarray(issued, float), rows)
    lo = np.full(len(loc), np.nan) if lo is None else np.asarray(lo, float)
    hi = np.full(len(loc), np.nan) if hi is None else np.asarray(hi, float)
    ok = np.isfinite(loc) & (rows >= 0) & (iss <= rows)
    lead = (rows + 1) - iss
    if lclass is None:
        ul = np.unique(lead[ok])
        lc = np.full(len(loc), int(round(ul[0])) if len(ul) == 1 and float(ul[0]).is_integer() else LG.BLOCK, np.int64)
    else:
        lc = np.broadcast_to(np.asarray(lclass, np.int64), (len(loc),))
    S = L.sources.copy()
    s = S.add(name, dense=True, numeric=True, qty=0)
    c = LG.Claims(
        int(ok.sum()), src=s, issued=iss[ok], a0=rows[ok], a1=a1[ok], qty=0,
        loc=loc[ok], lo=lo[ok], hi=hi[ok], lead=lead[ok], lclass=lc[ok],
    )
    keep = np.flatnonzero(L.claims.kind != LG.OUTCOME)
    base = LG._subset(L, keep)
    return LG.with_outcomes(LG.ClaimSet(LG.Claims.concat([base.claims, c]), S, L.tday, L.step, L.truth, dict(L.meta)))


def build_claim_set(
    y,
    tday,
    step,
    forecasts=None,
    *,
    peers=None,
    text_statements=None,
    agg="mean",
    add_derived=True,
    code_seed=0,
    max_peer_rows=PN.KEY_ROWS,
):
    """Build a bitemporal claim ClaimSet from raw arrays for frozen-weight inference or fine-tuning.

    Args:
        y: (N,) float target series (NaN = missing).
        tday: (N,) float days since epoch 2019-12-30 (a Monday).
        step: float step size in days (e.g. 1/24 for hourly, 1.0 for daily).
        forecasts: dict mapping source name -> dict with keys:
            - 'loc': (N,) float point/median forecasts
            - 'lo': optional (N,) float 5% quantile
            - 'hi': optional (N,) float 95% quantile
            - 'issued': optional (N,) float issue time in claim set row coordinates (default: row index, i.e. 1 step ahead)
            - 'lclass': optional int or (N,) int lead class (inferred if omitted)
        peers: optional dict {peer_name: (N,) float} or (K, N) float array of contemporaneous panel series.
        text_statements: optional dict mapping stream name -> list of dicts or dict of arrays with keys:
            'issued' (float row time), 'a0' (int start row), 'a1' (int end row),
            optional 'content' (n, 16), 'size', 'direction', 'surprise', 'conf', 'role', 'thread', 'watch'.
        agg: 'mean' or 'logmeanexp' (for log-variance targets).
        add_derived: whether to attach EventPFN's standard derived sources (last, drift, snaive, phase_mean, ar1, bg, peers).
        code_seed: integer seed for random source codes (overridden by fixed_codes during fine-tuning).
    """
    y = np.asarray(y, float)
    tday = np.asarray(tday, float)
    N = len(y)
    assert len(tday) == N, "y and tday must have the same length"

    peer_list = []
    if peers is not None:
        if isinstance(peers, dict):
            peer_list = [(str(k), np.asarray(v, float)) for k, v in peers.items()]
        else:
            arr = np.asarray(peers, float)
            if arr.ndim == 1:
                arr = arr[None, :]
            peer_list = [(f"peer_{i}", arr[i]) for i in range(len(arr))]

    truth = np.empty((1 + len(peer_list), N), float)
    truth[0] = y
    for i, (_, pv) in enumerate(peer_list, 1):
        truth[i] = pv

    S = LG.Sources(agg=[agg] * (1 + len(peer_list)))
    s0 = S.add("series", is_truth=True, dense=True, numeric=True, qty=0)
    claims_parts = [LG.truth_claims(y, s0, 0)]

    # Row-by-row claims for up to max_peer_rows peers; remaining peers live in truth for derived.peers
    if peer_list:
        rng = np.random.default_rng(int(code_seed) + 17)
        keep_idx = (
            list(range(len(peer_list)))
            if len(peer_list) <= max_peer_rows
            else sorted(rng.choice(len(peer_list), max_peer_rows, replace=False).tolist())
        )
        for j in keep_idx:
            pname, pv = peer_list[j]
            qty = j + 1
            sp = S.add(pname, is_truth=True, dense=True, numeric=True, qty=qty)
            claims_parts.append(LG.truth_claims(pv, sp, qty))

    if text_statements:
        for stream_name, st in text_statements.items():
            st_src = S.add(str(stream_name), dense=False, numeric=False, qty=0)
            if isinstance(st, list):
                if not st:
                    continue
                n = len(st)
                iss = np.array([float(x["issued"]) for x in st], float)
                a0 = np.array([int(x["a0"]) for x in st], np.int64)
                a1 = np.array([int(x.get("a1", int(x["a0"]) + 1)) for x in st], np.int64)
                content = np.zeros((n, LG.NCONTENT), np.float32)
                for i, x in enumerate(st):
                    if "content" in x and x["content"] is not None:
                        cvec = np.asarray(x["content"], np.float32)
                        content[i, :min(len(cvec), LG.NCONTENT)] = cvec[:LG.NCONTENT]
                kw = dict(
                    issued=iss, a0=a0, a1=a1, content=content,
                    size=np.array([float(x.get("size", np.nan)) for x in st], float),
                    direction=np.array([float(x.get("direction", np.nan)) for x in st], float),
                    surprise=np.array([float(x.get("surprise", np.nan)) for x in st], float),
                    conf=np.array([float(x.get("conf", np.nan)) for x in st], float),
                    role=np.array([int(x.get("role", -1)) for x in st], np.int64),
                    thread=np.array([int(x.get("thread", -1)) for x in st], np.int64),
                    watch=np.array([bool(x.get("watch", False)) for x in st], bool),
                )
                claims_parts.append(LG.Claims(n, kind=LG.STATEMENT, src=st_src, qty=0, **kw))
            else:
                iss = np.asarray(st["issued"], float)
                n = len(iss)
                if not n:
                    continue
                a0 = np.asarray(st["a0"], np.int64)
                a1 = np.asarray(st.get("a1", a0 + 1), np.int64)
                kw = dict(issued=iss, a0=a0, a1=a1)
                for f in ("content", "size", "direction", "surprise", "conf", "role", "thread", "watch"):
                    if f in st and st[f] is not None:
                        kw[f] = st[f]
                claims_parts.append(LG.Claims(n, kind=LG.STATEMENT, src=st_src, qty=0, **kw))

    L = LG.ClaimSet(LG.Claims.concat(claims_parts), S, tday, float(step), truth, meta={"code_seed": int(code_seed)})

    if forecasts:
        for fname, fc in forecasts.items():
            if isinstance(fc, np.ndarray):
                fc = {"loc": fc}
            L = add_forecasts(
                L, str(fname), fc["loc"],
                issued=fc.get("issued"), lo=fc.get("lo"), hi=fc.get("hi"),
                lclass=fc.get("lclass"), a1=fc.get("a1"), rows=fc.get("rows"),
            )

    if add_derived:
        L = DV.add(L)
    return L


def world_passes(L, rng, manifest, cfg, *, n_windows=12, drop_p=None, drop_all_bases_p=None, code_seed=0):
    """Build up to `n_windows` training passes from a world claim set `L` with independent source dropout."""
    drop_p = float(manifest["params"]["drop_source"]) if drop_p is None else float(drop_p)
    dab_p = float(cfg.get("drop_all_bases_p", 0.0) or 0.0) if drop_all_bases_p is None else float(drop_all_bases_p)
    n_win = min(int(n_windows), max(4, int(L.N) // 128))
    ends = list(MM.windows(rng, L, cfg, n=n_win))[:n_win]
    t_max = max(ends, default=0)
    out = []
    for te in ends:
        drop = draw_drop(rng, L, drop_p, drop_all_bases_p=dab_p)
        got = MM.drop_window(L, te, drop, t_max=t_max) if drop else None
        if got is not None:
            Lp, world = got
            p = dict(MM.build(Lp, te, cfg))
            p.update(MM.questions(rng, manifest, Lp, te, cfg, passmem=p, truth=L.truth, world=world))
        else:
            Lp = without_drawn(L, drop) if drop else L
            p = dict(MM.build(Lp, te, cfg))
            p.update(MM.questions(rng, manifest, Lp, te, cfg, passmem=p))
        p.pop("_lw", None)
        p.setdefault("code_seed", int(code_seed))
        out.append(p)
    return out


# ---------------------------------------------------------------- checkpoints & inference

def save_checkpoint(path, state_dict, cfg, step, sidecar=None):
    """Save an EventPFN evaluation checkpoint compatible with `load_model`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c_clean = {k: v for k, v in cfg.items() if k != "clamp"}
    sd = {k: (v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu()) for k, v in state_dict.items()}
    obj = dict(
        ema=sd,
        cfg_json=json.dumps(c_clean, default=str),
        step=int(step),
        sidecar_json=json.dumps(sidecar or {}, default=str),
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
    return path


def load_model(ckpt_path, device=None, bins_path=None, clamp_path=None):
    """Load a pretrained or fine-tuned EventPFN checkpoint -> (net, cfg, edges, sidecar)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    cfg = json.loads(raw["cfg_json"])
    side = json.loads(raw.get("sidecar_json") or "{}")
    edges = default_bins(bins_path)
    cfg["clamp"] = load_clamp(clamp_path)
    net = Mo.Net(cfg).to(dev)
    sd = raw.get("ema") or raw.get("model") or raw
    # Drop any compiled prefix if present
    sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    OP.sync_edges(net, edges)
    net.v9_edges = edges
    net.eval()
    return net, cfg, edges, side


def pass_end(issue, tail, N):
    issue = int(issue)
    if issue < 1 or issue > N:
        raise ValueError(f"issue row {issue} outside 1..{N}")
    return min(int(math.ceil(issue / tail)) * int(tail), int(N))


def score_passes(net, passes, micro=4):
    """Evaluate bar probabilities (Q_j, K) float64 for each pass under causal input clamping."""
    dev = next(net.parameters()).device
    edges = getattr(net, "v9_edges", None)
    bounds = Mo.guard_bounds((net.cfg or {}).get("clamp"), edges, (net.cfg or {}).get("claim_fields"))
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    was = net.training
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(passes), micro):
            ps = passes[i:i + micro]
            b = Mo.to_torch(Mo.collate(ps, net.cfg), dev)
            Mo.guard(b, bounds, targets=False)
            with torch.autocast(**amp):
                lg = net(b)["logits"]
            pr = torch.softmax(lg.float(), -1).double().cpu().numpy()
            for j, p in enumerate(ps):
                out.append(pr[j, :len(p["q_issue"])])
    net.train(was)
    return out


def build_one(Lr, e, ui, h, iv, qty, agg, cfg):
    given = [(LG.Question(int(t), h, iv, qty), False) for t in ui]
    p = MM.build(Lr, int(e), cfg)
    p.update(MM.questions(None, None, Lr, int(e), cfg, passmem=p, given=given))
    p.pop("_lw", None)
    n = len(given)
    fr = dict(cen=np.full(n, np.nan), scl=np.full(n, np.nan), z=np.full(n, np.nan), y=np.full(n, np.nan))
    for k, (q, _) in enumerate(given):
        fr["cen"][k] = float(p["frame_med"][qty])
        fr["scl"][k] = float(p["frame_sc"][qty])
        fr["z"][k] = float(p["z"][k, 0])
        if q.a1 <= Lr.N:
            fr["y"][k] = LG.aggregate(Lr.truth[qty, int(q.a0):int(q.a1)], agg)
    return p, fr


def predict(
    net,
    L,
    rows,
    horizon=1,
    interval=1,
    text=True,
    drop=None,
    *,
    qty=0,
    cfg=None,
    edges=None,
    micro=4,
    codes=None,
    chunk=48,
):
    """Frozen-weight or fine-tuned inference over target `rows` of claim set `L`.

    `net` may be a single Net or a list/tuple of Nets (e.g. the 2-seed ensemble [s1, s2]),
    whose 4,096-bin predictive probabilities are averaged equally.
    Returns dict with keys: rows, issue, end, P, edges, cen, scl, z, y, crps, logs, q (n, 99), point, sources.
    """
    nets = list(net) if isinstance(net, (list, tuple)) else [net]
    cfg = dict(cfg or nets[0].cfg)
    edges = np.asarray(edges if edges is not None else getattr(nets[0], "v9_edges", default_bins()), np.float64)
    names = list(drop or []) + ([] if text else ["text"])
    Lr = remove(L, names) if names else L
    if codes is not None:
        Lr = LG.ClaimSet(Lr.claims, Lr.sources, Lr.tday, Lr.step, Lr.truth, dict(Lr.meta, codes=codes))
    rows = np.asarray(rows, np.int64)
    h, iv, tail = int(horizon), int(interval), int(cfg["tail"])
    if h < 1 or iv < 1:
        raise ValueError("horizon and interval must be >= 1")
    issue = rows - h + 1
    ends = np.array([pass_end(t, tail, Lr.N) for t in issue], np.int64)
    agg = Lr.sources.agg[qty]
    n = len(rows)
    out = dict(
        rows=rows, issue=issue, end=ends, horizon=h, interval=iv, edges=edges,
        cen=np.full(n, np.nan), scl=np.full(n, np.nan), z=np.full(n, np.nan), y=np.full(n, np.nan),
        P=None, sources=list(Lr.sources.name),
    )
    items, where = [], []
    for e in np.unique(ends):
        pos = np.flatnonzero(ends == e)
        ui, inv = np.unique(issue[pos], return_inverse=True)
        items.append((int(e), ui))
        where.append((pos, inv))
    K = len(edges) - 1
    P = np.zeros((n, K), np.float64)
    ch = max(1, int(chunk) // micro) * micro
    for c0 in range(0, len(items), ch):
        wh = where[c0:c0 + ch]
        passes = []
        for (e, ui), (pos, inv) in zip(items[c0:c0 + ch], wh):
            p, fr = build_one(Lr, e, ui, h, iv, qty, agg, cfg)
            for k in range(len(fr["cen"])):
                sel = pos[inv == k]
                out["cen"][sel], out["scl"][sel], out["z"][sel] = fr["cen"][k], fr["scl"][k], fr["z"][k]
                if np.isfinite(fr["y"][k]):
                    out["y"][sel] = fr["y"][k]
            passes.append(p)
        for nt in nets:
            for pr, (pos, inv) in zip(score_passes(nt, passes, micro), wh):
                P[pos] += pr[inv] / len(nets)
    P /= np.maximum(P.sum(1, keepdims=True), 1e-300)
    out["P"] = P
    out["crps"], out["logs"] = SC.bar_scores(P, edges, out["z"], out["scl"])
    out["q"] = out["cen"][:, None] + out["scl"][:, None] * SC.bar_quantiles(P, edges)
    out["point"] = SC.bar_point(P, edges, out["cen"], out["scl"], agg)
    return out


def source_value(net, L, rows, groups, horizon=1, interval=1, text=True, drop=None, **kw):
    """Evaluate leave-group-out source removal (rebuilding derived sources via claims.without)."""
    base_drop = list(drop or [])
    base = predict(net, L, rows, horizon=horizon, interval=interval, text=text, drop=base_drop, **kw)
    base_cf = SC.crps_fine(base["y"], base["q"])
    items = groups.items() if isinstance(groups, dict) else [
        (g if isinstance(g, str) else "+".join(map(str, g)), g) for g in groups
    ]
    results = []
    for name, g in items:
        names = [g] if isinstance(g, str) else list(g)
        r = predict(net, L, rows, horizon=horizon, interval=interval, text=text, drop=base_drop + names, **kw)
        cf = SC.crps_fine(r["y"], r["q"])
        ok = np.isfinite(base_cf) & np.isfinite(cf)
        ca = float(np.mean(base_cf[ok])) if ok.any() else float("nan")
        cw = float(np.mean(cf[ok])) if ok.any() else float("nan")
        results.append(dict(
            group=name,
            removed=sorted(set(base["sources"]) - set(r["sources"])),
            n=int(ok.sum()),
            crps_all=ca,
            crps_without=cw,
            value_crps=cw - ca,
            ratio_without_over_all=cw / ca if ca else float("nan"),
        ))
    return results
