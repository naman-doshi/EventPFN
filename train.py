#!/usr/bin/env python3
"""Pretrain EventPFN-V2 from scratch (single-GPU or multi-GPU via torchrun).

Paper defaults (Table 6 / Appendix C):
  - Config:     configs/model_v2.json (45,916,352 parameters)
  - Prior:      configs/prior10.json  (manifest digest 639b1c889667)
  - Bins/Clamp: artifacts/bins_v10_4096.npy, artifacts/clamp_v10.npy
  - Objective:  0.25 * density NLL + 1.0 * twCRPS_10 (L6 auxiliary weight 0.15)
  - Optimiser:  Muon (lr=0.02, 2D hidden matrices) + AdamW (lr=3e-4, rest), WSD (1k warm, 20% cooldown)
  - EMA:        decay 0.9995 (cooled smoothly during WSD decay)
  - Seeds:      200001 (Seed 1), 200002 (Seed 2)
  - Budget:     40,000 steps x batch 128 = 5,120,000 passes per seed

Examples:
  # Single GPU (synthetic-only if corpus_v3.npz is not configured)
  python train.py --seed 200001 --out runs/s200001

  # 8-GPU DDP matching the paper's full V2 pretraining
  EVENTPFN_CORPUS=/path/to/corpus_v3.npz EVENTPFN_BANK=/path/to/bank_v3.npy \\
    torchrun --nproc_per_node=8 train.py --seed 200001 --steps 40000 --batch 128 --micro 16 --out runs/s200001
"""
import argparse
import concurrent.futures
import json
import math
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from eventpfn import corpus as CP
from eventpfn import inference as INF
from eventpfn import manifest as MF
from eventpfn import model as Mo
from eventpfn import optim as OP
from eventpfn import world as WD

_WORKER_STATE = {}


def _worker_init(manifest, cfg, real_share, n_windows):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _WORKER_STATE["manifest"] = manifest
    _WORKER_STATE["cfg"] = cfg
    _WORKER_STATE["real_share"] = float(real_share)
    _WORKER_STATE["n_windows"] = int(n_windows)


def _generate_world_passes(job):
    seed, world_idx = job
    m = _WORKER_STATE["manifest"]
    cfg = _WORKER_STATE["cfg"]
    real_share = _WORKER_STATE["real_share"]
    n_windows = _WORKER_STATE["n_windows"]
    rng_w = np.random.default_rng(np.random.SeedSequence([int(seed), int(world_idx), 0x574F524C]))
    use_real = bool(real_share > 0.0 and rng_w.random() < real_share)
    lat, recipe = WD.sample(rng_w, m, real=use_real, stage="mix")
    L = WD.build(lat, recipe)
    rng_p = np.random.default_rng(np.random.SeedSequence([int(seed), int(world_idx), 0x50415353]))
    cseed = int(rng_p.integers(2**31))
    return INF.world_passes(L, rng_p, m, cfg, n_windows=n_windows, code_seed=cseed)


class PassStream:
    """Deterministic per-rank stream of fresh observer-prior passes."""

    def __init__(self, seed, rank, world_size, manifest, cfg, real_share=0.45, n_windows=12, workers=4):
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.manifest = manifest
        self.cfg = cfg
        self.real_share = float(real_share)
        self.n_windows = int(n_windows)
        self.workers = int(workers)
        self.next_idx = self.rank
        self.buf = deque()
        self.pool = None
        self.pending = deque()
        if self.workers > 0:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            self.pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(manifest, cfg, real_share, n_windows),
            )
            for _ in range(self.workers * 2):
                self._submit()
        else:
            _worker_init(manifest, cfg, real_share, n_windows)

    def _submit(self):
        job = (self.seed, self.next_idx)
        self.next_idx += self.world_size
        self.pending.append(self.pool.submit(_generate_world_passes, job))

    def _fill(self):
        if self.pool is not None:
            while not self.buf:
                fut = self.pending.popleft()
                self._submit()
                try:
                    passes = fut.result()
                except Exception:
                    continue
                self.buf.extend(passes)
        else:
            while not self.buf:
                job = (self.seed, self.next_idx)
                self.next_idx += self.world_size
                try:
                    passes = _generate_world_passes(job)
                except Exception:
                    continue
                self.buf.extend(passes)

    def next_batch(self, n):
        out = []
        while len(out) < n:
            if not self.buf:
                self._fill()
            out.append(self.buf.popleft())
        return out

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)


def _setup_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def train(args):
    rank, world, local = _setup_dist()
    is_main = rank == 0

    if args.device:
        dev = torch.device(args.device)
    elif torch.cuda.is_available():
        dev = torch.device(f"cuda:{local}")
    else:
        dev = torch.device("cpu")

    torch.manual_seed(int(args.seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = Mo.load_cfg(args.config)
    manifest = MF.load(args.manifest)
    edges = INF.default_bins(args.bins)
    clamp = INF.load_clamp(args.clamp)
    cfg["clamp"] = clamp

    real_share = 0.0 if args.synthetic_only else float(manifest["shares"]["top"].get("real", 0.45))
    if real_share > 0.0 and not CP.corpus_available():
        if is_main:
            print(
                f"[train] Real pretraining corpus not found at {CP.V3}; "
                "falling back to synthetic-only worlds (set EVENTPFN_CORPUS/EVENTPFN_BANK for 45% real worlds).",
                flush=True,
            )
        real_share = 0.0

    if args.batch % world != 0:
        raise SystemExit(f"Global --batch {args.batch} must be divisible by world_size {world}")
    local_batch = args.batch // world
    micro = min(int(args.micro), local_batch)

    core = Mo.Net(cfg).to(dev)
    OP.sync_edges(core, edges)
    bounds = Mo.guard_bounds(clamp, edges, cfg.get("claim_fields"))
    fixed_w = bool(cfg.get("density_nll") or cfg.get("fixed_loss_weights"))

    opt = OP.make_optimizer(
        core, dev,
        lr=args.lr, opt_name=args.opt, muon_lr=args.muon_lr, wd=args.wd,
        batched_muon=True, ddp_shard=(world > 1 and dev.type == "cuda"),
    )
    ema = OP.EMA(core, decay=args.ema) if is_main else None

    start_step = 0
    if args.resume:
        raw = torch.load(args.resume, map_location="cpu", weights_only=False)
        core.load_state_dict(raw["model"])
        OP.sync_edges(core, edges)
        opt.load_state_dict(raw["opt"])
        if is_main and "ema" in raw:
            ema.load_state_dict(raw["ema"])
        start_step = int(raw.get("step", 0))
        if is_main:
            print(f"[train] Resumed from {args.resume} at step {start_step}", flush=True)

    net = core
    if args.compile and dev.type == "cuda":
        net = torch.compile(net)
    if world > 1:
        net = DDP(net, device_ids=[local] if dev.type == "cuda" else None, find_unused_parameters=False)

    out_dir = Path(args.out)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[train] EventPFN-{cfg.get('arch', 'v2')} | params={Mo.n_params(core):,} | "
            f"manifest={MF.digest(manifest)} | steps={args.steps} | batch={args.batch} "
            f"(local={local_batch}, micro={micro}) | real_share={real_share:.2f} | device={dev}",
            flush=True,
        )

    stream = PassStream(
        seed=args.seed, rank=rank, world_size=world,
        manifest=manifest, cfg=cfg, real_share=real_share,
        n_windows=args.windows_per_world, workers=args.workers,
    )
    if start_step > 0:
        stream.next_idx += start_step * world

    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    t0 = time.time()
    sidecar = dict(
        arch=cfg.get("arch", "v2"),
        params=Mo.n_params(core),
        manifest_digest=MF.digest(manifest),
        seed=int(args.seed),
        real_share=real_share,
        opt=args.opt,
        sched=args.sched,
        codes="random",
    )

    try:
        for step in range(start_step, args.steps):
            lrf = OP.lr_factor(step, args.steps, args.warm, floor=0.01, sched=args.sched, wsd_decay_frac=args.wsd_decay_frac)
            OP.set_opt_lr(opt, args.lr, lrf)
            opt.zero_grad(set_to_none=True)

            passes = stream.next_batch(local_batch)
            chunks = [passes[i:i + micro] for i in range(0, len(passes), micro)]
            nq = [sum(int(np.asarray(p["zmask"]).any(1).sum()) for p in c) for c in chunks]
            total_q = max(1, sum(nq))

            loss_sum = 0.0
            nll_sum = 0.0
            crps_sum = 0.0
            for ci, (chunk, wq) in enumerate(zip(chunks, nq)):
                sync_ctx = net.no_sync() if (world > 1 and ci < len(chunks) - 1) else _null_ctx()
                with sync_ctx:
                    b = Mo.to_torch(Mo.collate(chunk, cfg), dev)
                    Mo.guard(b, bounds, targets=True)
                    with torch.autocast(**amp):
                        out = net(b)
                    loss_val, parts = Mo.loss(
                        out["logits"], b["z"], b["zmask"], edges, cfg,
                        Mo.noise_target(b), out.get("aux"),
                        running=None if fixed_w else core.loss_norm,
                    )
                    w = wq / total_q
                    (loss_val * w).backward()
                    loss_sum += float(loss_val.detach()) * w
                    nll_sum += float(parts["nll"].detach()) * w
                    crps_sum += float(parts["crps"].detach()) * w

            gnorm = float(OP.clip_grad_norm(opt, core, max_norm=1.0))
            opt.step()

            if is_main:
                ed = OP.ema_decay_at(step, args.steps, args.warm, args.ema, sched=args.sched, wsd_decay_frac=args.wsd_decay_frac)
                ema.update(core, decay=ed)

            done = step + 1
            if is_main and (done == 1 or done % args.log_every == 0 or done == args.steps):
                elapsed = time.time() - t0
                seq_s = (done - start_step) * args.batch / max(elapsed, 1e-6)
                print(
                    f"step {done:6d}/{args.steps} | loss={loss_sum:.4f} nll={nll_sum:.4f} crps={crps_sum:.4f} | "
                    f"gnorm={gnorm:.2f} lrf={lrf:.4f} | {seq_s:.1f} seq/s",
                    flush=True,
                )

            if is_main and args.ckpt_every > 0 and (done % args.ckpt_every == 0 or done == args.steps):
                INF.save_checkpoint(
                    out_dir / f"eventpfn_v2_step{done}.pt",
                    ema.sd, cfg, done, sidecar=dict(sidecar, step=done),
                )
                torch.save(
                    dict(model=core.state_dict(), opt=opt.state_dict(), ema=ema.state_dict(), step=done),
                    out_dir / "resume_latest.pt",
                )

        if is_main:
            final_path = INF.save_checkpoint(
                out_dir / "eventpfn_v2_final.pt",
                ema.sd, cfg, args.steps, sidecar=dict(sidecar, step=args.steps),
            )
            print(f"[train] Saved final EMA checkpoint: {final_path}", flush=True)
    finally:
        stream.close()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Pretrain EventPFN-V2 on the observer prior.")
    ap.add_argument("--config", default=str(INF.DEFAULT_CFG))
    ap.add_argument("--manifest", default=str(INF.DEFAULT_MANIFEST))
    ap.add_argument("--bins", default=str(INF.DEFAULT_BINS))
    ap.add_argument("--clamp", default=str(INF.DEFAULT_CLAMP))
    ap.add_argument("--out", default="runs/eventpfn_v2")
    ap.add_argument("--seed", type=int, default=200001)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--windows-per-world", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--opt", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--sched", choices=("wsd", "cosine"), default="wsd")
    ap.add_argument("--warm", type=int, default=1000)
    ap.add_argument("--wsd-decay-frac", type=float, default=0.20)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
