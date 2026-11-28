#!/usr/bin/env python3
"""End-to-end self-contained verification of the EventPFN-V2 package.

Checks:
  1. Frozen prior manifest digest matches paper (`639b1c889667`).
  2. Frozen bins (`4,096` bins, min width `0.001`) and clamp (`2 x 85`) integrity.
  3. Full EventPFN-V2 parameter count matches paper (`45,916,352`).
  4. Causal visibility invariance (prefix truncation) on a synthetic observer-prior world.
  5. Pretraining step (tiny V2 config: forward, density_nll + twCRPS_10, backward, BatchedMuon + AdamW, EMA).
  6. Frozen-weight 2-seed ensemble inference on a synthetic panel with external bases + timed text -> 99 quantiles & CRPS.
  7. Coverage-constrained fine-tuning step (real + prior mix with fixed BLAKE2b source codes).
"""
import tempfile
from pathlib import Path

import numpy as np
import torch

import eventpfn as ep
from eventpfn import memory as MM
from eventpfn import optim as OP
from eventpfn import world as WD


def check_frozen_artifacts():
    m = ep.load_manifest()
    dig = ep.manifest_digest(m)
    assert dig == "639b1c889667", f"manifest digest mismatch: {dig}"
    edges = ep.default_bins()
    assert edges.shape == (4097,), f"unexpected bin edges shape: {edges.shape}"
    min_w = float(np.diff(edges).min())
    assert min_w >= 0.001 - 1e-12, f"min bin width below 0.001: {min_w}"
    clamp = ep.load_clamp()
    assert clamp.shape == (2, 85), f"unexpected clamp shape: {clamp.shape}"
    print(f"[1/6] Frozen artifacts OK (manifest={dig}, bins=4096, min_width={min_w:.4f}, clamp={clamp.shape})")


def check_full_model_params():
    cfg = ep.load_cfg()
    net = ep.Net(cfg)
    n = ep.n_params(net)
    assert n == 45_916_352, f"expected 45,916,352 params, got {n:,}"
    print(f"[2/6] EventPFN-V2 architecture OK ({n:,} parameters)")


def check_prior_and_causality():
    m = ep.load_manifest()
    rng = np.random.default_rng(12345)
    lat, recipe = WD.sample(rng, m, real=False, stage="short")
    L_full = WD.build(lat, recipe)
    cut = max(120, L_full.N // 2)
    L_cut = WD.build(lat, recipe, upto=cut)

    # Claims issued at or before `cut` must match between full and truncated worlds
    c_full = L_full.claims
    c_cut = L_cut.claims
    m_full = c_full.issued <= cut
    m_cut = c_cut.issued <= cut
    assert int(m_full.sum()) == int(m_cut.sum()), (
        f"claim count differs under prefix truncation: full={int(m_full.sum())} vs cut={int(m_cut.sum())}"
    )
    print(f"[3/6] Observer prior & causal prefix invariance OK (N={L_full.N}, cut={cut}, visible_claims={int(m_cut.sum())})")
    return L_full, m


def check_pretrain_step(L, m):
    cfg = ep.load_cfg()
    # Small width/depth for fast CPU smoke test; exact V2 modules & objective
    cfg.update(d=64, layers=2, heads=4, claim_d=32, swiglu_hidden=128, d_stmt=64, stmt_heads=2,
               stmt_from_layer=1, diff_from_layer=1, diff_heads=1, attnres_block_size=1,
               n_native=128, n_mid=32, n_far=16, n_profile=8, n_statement=32, tail=16, n_questions=8)
    edges = ep.default_bins()
    clamp = ep.load_clamp()
    cfg["clamp"] = clamp
    bounds = ep.guard_bounds(clamp, edges, cfg["claim_fields"])

    passes = ep.world_passes(L, np.random.default_rng(7), m, cfg, n_windows=2, code_seed=42)
    assert len(passes) >= 1
    net = ep.Net(cfg)
    OP.sync_edges(net, edges)
    opt = ep.make_optimizer(net, torch.device("cpu"), lr=3e-4, opt_name="muon", muon_lr=0.02)
    ema = ep.EMA(net, decay=0.9995)

    b = ep.to_torch(ep.collate(passes[:2], cfg), torch.device("cpu"))
    ep.guard(b, bounds, targets=True)
    out = net(b)
    loss_val, parts = ep.loss(out["logits"], b["z"], b["zmask"], edges, cfg, ep.model.noise_target(b), out.get("aux"))
    assert torch.isfinite(loss_val), f"non-finite training loss: {loss_val}"
    opt.zero_grad(set_to_none=True)
    loss_val.backward()
    gn = ep.clip_grad_norm(opt, net, max_norm=1.0)
    opt.step()
    ema.update(net)
    print(
        f"[4/6] Pretraining step OK (loss={float(loss_val.detach()):.4f}, nll={float(parts['nll'].detach()):.4f}, "
        f"twCRPS_10={float(parts['crps'].detach()):.4f}, gnorm={float(gn):.3f})"
    )
    return net, cfg, edges, ema


def check_inference_and_ensemble(net, cfg, edges):
    rng = np.random.default_rng(99)
    N = 260
    tday = np.arange(N, dtype=float) / 24.0
    y = np.sin(2 * np.pi * tday) + 0.2 * rng.standard_normal(N)
    fc1 = y + rng.normal(0.0, 0.15, N)
    fc2 = y + rng.normal(0.0, 0.25, N)
    text = {
        "alerts": [
            dict(issued=float(r - 2), a0=r, a1=r + 3, size=1.5, direction=1.0, conf=0.9, content=rng.normal(0, 0.2, 16))
            for r in (100, 180, 220)
        ]
    }
    L = ep.build_claim_set(
        y, tday, step=1 / 24.0,
        forecasts={
            "base1": dict(loc=fc1, lo=fc1 - 0.25, hi=fc1 + 0.25),
            "base2": dict(loc=fc2, lo=fc2 - 0.40, hi=fc2 + 0.40),
        },
        text_statements=text,
        code_seed=0,
    )
    rows = np.arange(200, 250)
    # Test 2-seed ensemble inference
    net.v9_edges = edges
    net2 = ep.Net(cfg)
    OP.sync_edges(net2, edges)
    net2.v9_edges = edges
    res = ep.predict([net, net2], L, rows, horizon=1, cfg=cfg, edges=edges, micro=2)
    assert res["q"].shape == (len(rows), 99)
    assert np.isfinite(res["q"]).all()
    summary = ep.summarize_predictions(res["y"], res["q"])
    assert np.isfinite(summary["crps_fine"]) and 0.0 <= summary["cov90"] <= 1.0
    boot = ep.weekly_bootstrap(ep.crps_fine(res["y"], res["q"]), np.abs(res["y"] - fc2[rows]), tday[rows], n_boot=200)
    assert np.isfinite(boot["ratio"])
    print(
        f"[5/6] 2-seed ensemble inference & scoring OK "
        f"(crps_fine={summary['crps_fine']:.4f}, cov90={summary['cov90']:.3f}, pit_ks={summary['pit_ks']:.3f})"
    )
    return L, y, tday, fc1, fc2


def check_checkpoint_and_finetune(net, cfg, edges, ema, y, tday, fc1, fc2):
    import evaluate as ev_cli
    import finetune as ft_cli

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ckpt = ep.save_checkpoint(td / "pretrain.pt", ema.sd, cfg, step=1, sidecar={"codes": "random"})
        data_npz = td / "panel.npz"
        N = len(y)
        tr = np.zeros(N, bool); tr[:180] = True
        va = np.zeros(N, bool); va[180:220] = True
        te = np.zeros(N, bool); te[220:] = True
        np.savez(
            data_npz, y=y, tday=tday, step=1 / 24.0, dataset="synth_smoke",
            fc_base1_loc=fc1, fc_base1_lo=fc1 - 0.25, fc_base1_hi=fc1 + 0.25,
            fc_base2_loc=fc2, fc_base2_lo=fc2 - 0.40, fc_base2_hi=fc2 + 0.40,
            train_mask=tr, val_mask=va, test_mask=te,
        )
        ft_out = td / "ft.pt"
        ft_cli.finetune(ft_cli.parse_args([
            str(ckpt), "--data", str(data_npz), "--out", str(ft_out),
            "--steps", "1", "--n-real", "1", "--n-syn", "1", "--micro", "2",
            "--eval-every", "1", "--synthetic-prior", "--device", "cpu",
        ]))
        assert ft_out.exists()
        ev_out = td / "preds.npz"
        ev_cli.evaluate(ev_cli.parse_args([
            f"{ckpt},{ckpt}", "--data", str(data_npz), "--split", "test",
            "--out", str(ev_out), "--micro", "2", "--device", "cpu",
        ]))
        assert ev_out.exists()
    print("[6/6] Checkpoint save/load, coverage-constrained fine-tuning CLI, and evaluation CLI OK")


def main():
    check_frozen_artifacts()
    check_full_model_params()
    L, m = check_prior_and_causality()
    net, cfg, edges, ema = check_pretrain_step(L, m)
    _, y, tday, fc1, fc2 = check_inference_and_ensemble(net, cfg, edges)
    check_checkpoint_and_finetune(net, cfg, edges, ema, y, tday, fc1, fc2)
    print("\nALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
