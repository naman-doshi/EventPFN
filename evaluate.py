#!/usr/bin/env python3
"""Evaluate frozen-weight or fine-tuned EventPFN-V2 (single seed or 2-seed ensemble) on a panel `.npz`.

Examples:
  # Single checkpoint
  python evaluate.py path/to/eventpfn_v2_s1.pt --data panel.npz --split test --out preds.npz

  # Two-seed frozen-weight ensemble (paper primary model)
  python evaluate.py s200001.pt,s200002.pt --data panel.npz --split test --out preds_ens2.npz --source-removal
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eventpfn import inference as INF
from eventpfn import scoring as SC
from finetune import CODES_SEED, load_panel_npz


def evaluate(args):
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpts = [c.strip() for c in args.ckpts.split(",") if c.strip()]
    nets, cfgs, edges_list, sides = [], [], [], []
    for c in ckpts:
        net, cfg, edges, side = INF.load_model(c, device=dev, bins_path=args.bins, clamp_path=args.clamp)
        nets.append(net)
        cfgs.append(cfg)
        edges_list.append(edges)
        sides.append(side)

    panel = load_panel_npz(args.data)
    use_fixed = any(s.get("codes") == "fixed" for s in sides)
    if use_fixed:
        for L in panel["claim_sets"].values():
            L.meta["codes"] = INF.fixed_codes(panel["dataset"], L.sources.name, seed=CODES_SEED)

    all_y, all_q, all_pt, all_k, all_r, all_t = [], [], [], [], [], []
    for k, L in sorted(panel["claim_sets"].items()):
        rows = panel["splits"][k][args.split]
        if not len(rows):
            continue
        res = INF.predict(
            nets, L, rows,
            horizon=args.horizon, interval=args.interval,
            text=not args.no_text,
            drop=args.drop.split(",") if args.drop else None,
            cfg=cfgs[0], edges=edges_list[0],
            micro=args.micro,
            codes=L.meta.get("codes") if use_fixed else None,
        )
        all_y.append(res["y"])
        all_q.append(res["q"])
        all_pt.append(res["point"])
        all_k.append(np.full(len(rows), k, np.int64))
        all_r.append(rows)
        all_t.append(L.tday[rows])

    if not all_y:
        raise SystemExit(f"No rows found in split {args.split!r}")

    y = np.concatenate(all_y)
    q = np.concatenate(all_q, axis=0)
    pt = np.concatenate(all_pt)
    ks = np.concatenate(all_k)
    rs = np.concatenate(all_r)
    tday = np.concatenate(all_t)

    metrics = SC.summarize_predictions(y, q)
    summary = dict(
        dataset=panel["dataset"],
        split=args.split,
        ckpts=ckpts,
        horizon=args.horizon,
        text=not args.no_text,
        metrics=metrics,
    )

    if args.source_removal:
        groups = list(panel["sources"]) + ["text", "derived"]
        ablation = {}
        for g in groups:
            gy, gq = [], []
            for k, L in sorted(panel["claim_sets"].items()):
                rows = panel["splits"][k][args.split]
                if not len(rows):
                    continue
                try:
                    ids = INF.source_ids(L, [g])
                except KeyError:
                    continue
                if not ids:
                    continue
                r = INF.predict(
                    nets, L, rows,
                    horizon=args.horizon, interval=args.interval,
                    text=not args.no_text, drop=[g],
                    cfg=cfgs[0], edges=edges_list[0], micro=args.micro,
                    codes=L.meta.get("codes") if use_fixed else None,
                )
                gy.append(r["y"])
                gq.append(r["q"])
            if gy:
                gm = SC.summarize_predictions(np.concatenate(gy), np.concatenate(gq, axis=0))
                ablation[g] = dict(
                    crps_without=gm["crps_fine"],
                    ratio_without_over_all=gm["crps_fine"] / metrics["crps_fine"],
                    cov90=gm["cov90"],
                )
        summary["source_removal"] = ablation

    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, y=y, q=q, point=pt, key=ks, row=rs, tday=tday, levels=SC.LEVELS99)
        out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate EventPFN-V2 on a panel dataset (.npz).")
    ap.add_argument("ckpts", help="Checkpoint path(s), comma-separated for ensembling (e.g. s1.pt,s2.pt)")
    ap.add_argument("--data", required=True, help="Path to panel dataset (.npz)")
    ap.add_argument("--split", choices=("train", "val", "test"), default="test")
    ap.add_argument("--out", default=None, help="Optional output .npz path for exported 99 quantiles")
    ap.add_argument("--bins", default=str(INF.DEFAULT_BINS))
    ap.add_argument("--clamp", default=str(INF.DEFAULT_CLAMP))
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--interval", type=int, default=1)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--drop", default=None, help="Comma-separated source names or groups to drop")
    ap.add_argument("--source-removal", action="store_true", help="Also run leave-one-source-out ablations")
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


if __name__ == "__main__":
    evaluate(parse_args())
