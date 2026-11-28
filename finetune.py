#!/usr/bin/env python3
"""Coverage-constrained fine-tuning and refitting of a pretrained EventPFN-V2 checkpoint.

Paper protocol (Section 5.3 & Appendix C.5):
  - Mixes 8 real training passes + 8 fresh prior passes per step (limits forgetting)
  - Fixed BLAKE2b source identity codes per (dataset, source_name)
  - Source dropout 0.15; all text dropped in 25% of real passes; L6 auxiliary loss disabled
  - AdamW (wd=0.01), 3% linear warmup + cosine decay to 10%, grad clip 1.0
  - Coverage-constrained early stopping: eligible checkpoints must satisfy validation cov90 in [0.86, 0.94]
  - Refit mode (`--refit --stop S`): refits from pretrained weights on train+val rows for fixed S steps

Input dataset format: a `.npz` panel file (see README.md for the exact schema).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from eventpfn import corpus as CP
from eventpfn import inference as INF
from eventpfn import claims as LG
from eventpfn import manifest as MF
from eventpfn import memory as MM
from eventpfn import model as Mo
from eventpfn import scoring as SC
from eventpfn import world as WD

NOTEXT_P = 0.25
CODES_SEED = 0


def lr_at(step, total, warm_frac=0.03, floor=0.10):
    warm = max(1, int(round(warm_frac * total)))
    if step < warm:
        return (step + 1) / warm
    t = min(1.0, (step - warm) / max(1, total - warm))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))


def load_panel_npz(path):
    """Load a standardised panel `.npz` into per-series claim sets and train/val/test row splits.

    Expected keys in `.npz`:
      - y:         (K, N) or (N,) float target series
      - tday:      (N,) float days since 2019-12-30
      - step:      scalar float days per step (e.g. 1/24 or 1.0)
      - agg:       optional string ('mean' or 'logmeanexp')
      - dataset:   optional string dataset identifier (for fixed source code hashing)
      - fc_<name>_loc:    (K, N) or (N,) float external forecast medians
      - fc_<name>_lo:     optional (K, N) or (N,) float 5% quantiles
      - fc_<name>_hi:     optional (K, N) or (N,) float 95% quantiles
      - fc_<name>_issued: optional (K, N) or (N,) float issue row indices
      - text_json: optional JSON string mapping stream_name -> list of dicts (per key or shared)
      - train_mask, val_mask, test_mask: optional (K, N) or (N,) bool masks
    """
    z = np.load(path, allow_pickle=True)
    y = np.asarray(z["y"], float)
    if y.ndim == 1:
        y = y[None, :]
    K, N = y.shape
    tday = np.asarray(z["tday"], float)
    step = float(z["step"])
    agg = str(z["agg"].item()) if "agg" in z else "mean"
    dataset = str(z["dataset"].item()) if "dataset" in z else Path(path).stem

    fc_names = sorted({k[3:-4] for k in z.files if k.startswith("fc_") and k.endswith("_loc")})

    def _mat(key):
        if key not in z:
            return None
        arr = np.asarray(z[key], float)
        return arr[None, :] if arr.ndim == 1 else arr

    fc_mats = {
        nm: dict(
            loc=_mat(f"fc_{nm}_loc"),
            lo=_mat(f"fc_{nm}_lo"),
            hi=_mat(f"fc_{nm}_hi"),
            issued=_mat(f"fc_{nm}_issued"),
        )
        for nm in fc_names
    }
    text_all = json.loads(str(z["text_json"].item())) if "text_json" in z else None

    def _mask(key):
        if key not in z:
            return None
        m = np.asarray(z[key], bool)
        return m[None, :] if m.ndim == 1 else m

    train_m = _mask("train_mask")
    val_m = _mask("val_mask")
    test_m = _mask("test_mask")
    if train_m is None and val_m is None and test_m is None:
        # Default chronological 60% / 20% / 20% split
        c1, c2 = int(0.6 * N), int(0.8 * N)
        train_m = np.zeros((K, N), bool); train_m[:, :c1] = True
        val_m = np.zeros((K, N), bool); val_m[:, c1:c2] = True
        test_m = np.zeros((K, N), bool); test_m[:, c2:] = True

    claim_sets = {}
    splits = {}
    for k in range(K):
        peers = {f"peer_{j}": y[j] for j in range(K) if j != k} if K > 1 else None
        fcs = {}
        for nm, d in fc_mats.items():
            fcs[nm] = {kk: (vv[k] if vv is not None else None) for kk, vv in d.items()}
        t_k = None
        if isinstance(text_all, dict):
            if str(k) in text_all:
                t_k = text_all[str(k)]
            else:
                t_k = text_all
        L = INF.build_claim_set(
            y[k], tday, step, forecasts=fcs, peers=peers, text_statements=t_k, agg=agg, code_seed=k,
        )
        claim_sets[k] = L
        splits[k] = dict(
            train=np.flatnonzero(train_m[k]) if train_m is not None else np.zeros(0, np.int64),
            val=np.flatnonzero(val_m[k]) if val_m is not None else np.zeros(0, np.int64),
            test=np.flatnonzero(test_m[k]) if test_m is not None else np.zeros(0, np.int64),
        )
    return dict(dataset=dataset, claim_sets=claim_sets, splits=splits, tday=tday, step=step, sources=fc_names)


def draw_real_pass(panel, rng, cfg, horizon, drop_p, refit=False):
    tail, nq = int(cfg["tail"]), int(cfg["n_questions"])
    min_issue = tail + 16
    eligible = []
    weights = []
    for k, sp in panel["splits"].items():
        tr = np.sort(np.concatenate([sp["train"], sp["val"]])) if refit else sp["train"]
        cut = int(sp["val"].min()) if (len(sp["val"]) and not refit) else panel["claim_sets"][k].N
        tr = tr[(tr < cut) & (tr - horizon + 1 >= min_issue)]
        if len(tr):
            eligible.append((k, tr))
            weights.append(len(tr))
    if not eligible:
        raise RuntimeError("No eligible training rows with sufficient history (>= tail + 16)")
    w = np.asarray(weights, float)
    k, tr = eligible[int(rng.choice(len(eligible), p=w / w.sum()))]
    L = panel["claim_sets"][k]
    tgt = int(tr[rng.integers(len(tr))])
    t_end = tgt - horizon + 1
    iss = tr - horizon + 1
    iss = iss[(iss > t_end - tail) & (iss < t_end)]
    if len(iss) > nq - 1:
        iss = np.sort(rng.choice(iss, nq - 1, replace=False))
    iss = np.r_[iss, t_end].astype(np.int64)

    drop_ids = INF.draw_drop(rng, L, drop_p, drop_all_bases_p=float(cfg.get("drop_all_bases_p", 0.0) or 0.0))
    if rng.random() < NOTEXT_P:
        drop_ids = sorted(set(drop_ids) | set(INF.source_ids(L, ["text"])))
    Lr = INF.without_drawn(L, drop_ids) if drop_ids else L
    Lr = LG.ClaimSet(Lr.claims, Lr.sources, Lr.tday, Lr.step, Lr.truth, dict(Lr.meta, codes=L.meta["codes"]))
    given = [(LG.Question(int(t), horizon, 1, 0), False) for t in iss]
    p = dict(MM.build(Lr, int(t_end), cfg))
    p.update(MM.questions(None, None, Lr, int(t_end), cfg, passmem=p, given=given))
    p.pop("_lw", None)
    return p


def draw_prior_passes(rng, manifest, cfg, n_needed, real_share=0.0):
    out = []
    while len(out) < n_needed:
        use_real = bool(real_share > 0.0 and rng.random() < real_share)
        try:
            lat, recipe = WD.sample(rng, manifest, real=use_real, stage="mix")
            L = WD.build(lat, recipe)
            ps = INF.world_passes(L, rng, manifest, cfg, n_windows=max(4, n_needed), code_seed=int(rng.integers(2**31)))
            out.extend(ps)
        except Exception:
            continue
    return out[:n_needed]


def validate_panel(net, panel, cfg, edges, horizon=1, n_val=3000, seed=0):
    allv = [(k, int(r)) for k, sp in panel["splits"].items() for r in sp["val"]]
    if not allv:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    take = allv if len(allv) <= n_val else [allv[i] for i in np.sort(rng.choice(len(allv), n_val, replace=False))]
    crps_all, in90_all = [], []
    for k in sorted({kk for kk, _ in take}):
        rows = np.array([r for kk, r in take if kk == k], np.int64)
        L = panel["claim_sets"][k]
        p = INF.predict(net, L, rows, horizon=horizon, cfg=cfg, edges=edges, codes=L.meta["codes"])
        cf = SC.crps_fine(p["y"], p["q"])
        ok = np.isfinite(cf)
        if ok.any():
            crps_all.append(cf[ok])
            in90_all.append(((p["y"][ok] >= p["q"][ok, 4]) & (p["y"][ok] <= p["q"][ok, 94])).astype(float))
    return (
        float(np.mean(np.concatenate(crps_all))) if crps_all else float("nan"),
        float(np.mean(np.concatenate(in90_all))) if in90_all else float("nan"),
    )


def finetune(args):
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net, cfg, edges, side = INF.load_model(args.ckpt, device=dev, bins_path=args.bins, clamp_path=args.clamp)
    if side.get("codes") == "fixed":
        raise SystemExit("Input checkpoint is already fine-tuned; start from a pretrained checkpoint.")

    # Disable auxiliary L6 supervision during dataset adaptation (Section 5.3 / Appendix C.5)
    cfg = dict(cfg, mid_loss_weight=0.0)
    net.cfg = cfg
    bounds = Mo.guard_bounds(cfg.get("clamp"), edges, cfg.get("claim_fields"))
    fixed_w = bool(cfg.get("density_nll") or cfg.get("fixed_loss_weights"))

    manifest = MF.load(args.manifest)
    drop_p = float(manifest["params"]["drop_source"])
    real_prior_share = 0.0 if (args.synthetic_prior or not CP.corpus_available()) else float(manifest["shares"]["top"].get("real", 0.45))

    panel = load_panel_npz(args.data)
    for k, L in panel["claim_sets"].items():
        L.meta["codes"] = INF.fixed_codes(panel["dataset"], L.sources.name, seed=CODES_SEED)

    lo_cov, hi_cov = (float(x) for x in args.cov_band.split(",")) if args.cov_band else (None, None)
    opt = torch.optim.AdamW(Mo.param_groups(net, wd=0.01), lr=args.lr, betas=(0.9, 0.95), fused=(dev.type == "cuda"))
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda"))
    rng = np.random.default_rng(int(args.seed))

    total = int(args.stop) if args.refit else int(args.steps)
    best_in_band = None
    best_fallback = None
    best = None
    curve = []
    t0 = time.time()

    def evaluate(step):
        nonlocal best, best_in_band, best_fallback
        if args.refit:
            return
        net.eval()
        crps, c90 = validate_panel(net, panel, cfg, edges, horizon=args.horizon, n_val=args.n_val, seed=0)
        net.train()
        in_band = True if lo_cov is None else (np.isfinite(c90) and lo_cov <= c90 <= hi_cov)
        cov_dist = abs(c90 - 0.90) if np.isfinite(c90) else float("inf")
        curve.append(dict(step=step, crps=crps, cov90=c90, in_cov_band=in_band, seconds=round(time.time() - t0, 1)))
        tag = "" if lo_cov is None else (" [IN band]" if in_band else " [OUT band]")
        print(f"  step {step:5d} | val_crps={crps:.6f} cov90={c90:.4f}{tag}", flush=True)
        sd_copy = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if lo_cov is None:
            if best is None or crps < best[0]:
                best = (crps, step, sd_copy)
        else:
            if in_band and (best_in_band is None or crps < best_in_band[0]):
                best_in_band = (crps, step, sd_copy)
            fb_key = (cov_dist, crps)
            if best_fallback is None or fb_key < best_fallback[0]:
                best_fallback = (fb_key, crps, step, sd_copy)
            best = best_in_band if best_in_band is not None else best_fallback[1:]

    evaluate(0)
    net.train()
    prior_buf = []

    for step in range(total):
        f = lr_at(step, int(args.steps)) if step < int(args.steps) else 0.10
        for g in opt.param_groups:
            g["lr"] = args.lr * f

        real_ps = [draw_real_pass(panel, rng, cfg, args.horizon, drop_p, refit=args.refit) for _ in range(args.n_real)]
        while len(prior_buf) < args.n_syn:
            prior_buf.extend(draw_prior_passes(rng, manifest, cfg, max(args.n_syn, 8), real_share=real_prior_share))
        syn_ps = prior_buf[:args.n_syn]
        prior_buf = prior_buf[args.n_syn:]
        batch = real_ps + syn_ps

        opt.zero_grad(set_to_none=True)
        micro = args.micro or len(batch)
        chunks = [batch[i:i + micro] for i in range(0, len(batch), micro)]
        nq = [sum(int(np.asarray(p["zmask"]).any(1).sum()) for p in c) for c in chunks]
        total_q = max(1, sum(nq))

        for chunk, wq in zip(chunks, nq):
            b = Mo.to_torch(Mo.collate(chunk, cfg), dev)
            Mo.guard(b, bounds, targets=True)
            with torch.autocast(**amp):
                out = net(b)
            loss_val, _ = Mo.loss(
                out["logits"], b["z"], b["zmask"], edges, cfg,
                Mo.noise_target(b), out.get("aux"),
                running=None if fixed_w else net.loss_norm,
            )
            (loss_val * (wq / total_q)).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        done = step + 1
        if not args.refit and (done % args.eval_every == 0 or done == total):
            evaluate(done)
            if args.patience > 0 and best is not None and done - best[1] >= args.patience:
                print(f"  Early stop at step {done} (best step {best[1]})", flush=True)
                break

    if args.refit or best is None:
        best = (None, total, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})

    out_path = Path(args.out)
    side2 = dict(
        side,
        source_ckpt=str(args.ckpt),
        dataset=panel["dataset"],
        codes="fixed",
        codes_seed=CODES_SEED,
        best_step=int(best[1]),
        refit=bool(args.refit),
        lr=float(args.lr),
        cov_band=[lo_cov, hi_cov] if lo_cov is not None else None,
        curve=curve,
    )
    INF.save_checkpoint(out_path, best[2], cfg, best[1], sidecar=side2)
    out_path.with_suffix(".json").write_text(json.dumps(side2, indent=2, default=str))
    print(f"[finetune] Saved {out_path} (kept step {best[1]})", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Coverage-constrained fine-tuning / refitting for EventPFN-V2.")
    ap.add_argument("ckpt", help="Path to pretrained EventPFN-V2 checkpoint (.pt)")
    ap.add_argument("--data", required=True, help="Path to panel dataset (.npz)")
    ap.add_argument("--out", required=True, help="Output checkpoint path (.pt)")
    ap.add_argument("--manifest", default=str(INF.DEFAULT_MANIFEST))
    ap.add_argument("--bins", default=str(INF.DEFAULT_BINS))
    ap.add_argument("--clamp", default=str(INF.DEFAULT_CLAMP))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--n-real", type=int, default=8)
    ap.add_argument("--n-syn", type=int, default=8)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--patience", type=int, default=1000)
    ap.add_argument("--cov-band", default="0.86,0.94", help="Eligible cov90 band LOW,HIGH (empty to disable)")
    ap.add_argument("--refit", action="store_true", help="Refit on train+val for --stop steps (no early stopping)")
    ap.add_argument("--stop", type=int, default=None, help="Fixed step count for --refit")
    ap.add_argument("--synthetic-prior", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


if __name__ == "__main__":
    finetune(parse_args())
