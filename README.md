# EventPFN-V2

Minimal, self-contained reproduction package for **EventPFN: Amortised In-Context Forecast Combination over Timed Claims**.

Contains only the core code and frozen artefacts required to reproduce **EventPFN-V2** (45,916,352 parameters):
- The **observer prior** (`configs/prior10.json`, manifest digest `639b1c889667`)
- The **bitemporal claim claim set**, derived sources (including online Bates–Granger combinations), 11-statistic records, and causal memory/question pass construction
- The **EventPFN-V2 transformer** (`configs/model_v2.json`): `ClaimPoolV2`, dual-depth differentiable GLS (`MultiHeadErrorCovV2`), 12-layer `BlockV2` with 2D RoPE (issue & about time), `DepthAttnRes`, `StmtCrossAttn`, `ClaimReadoutV2`, `StudentTResidualHead`, and bounded-tail proper scoring objective (`0.25 * density NLL + 1.0 * twCRPS_10`)
- **Pretraining** (`train.py`: Muon + AdamW, WSD schedule, EMA, single-GPU and `torchrun` DDP)
- **Coverage-constrained fine-tuning & refitting** (`finetune.py`: 8 real + 8 prior passes/step, fixed BLAKE2b source codes, `cov90 in [0.86, 0.94]`)
- **Frozen-weight / 2-seed ensemble inference & scoring** (`evaluate.py`: 99 quantiles, `crps_fine`, `cov90`, `IS90`, PIT KS, weekly block bootstrap, leave-group-out source removal)

## Layout

```text
EventPFN/
├── configs/
│   ├── model_v2.json          # 45.92M EventPFN-V2 architecture & loss specification
│   └── prior10.json           # Frozen V2 observer prior manifest (digest 639b1c889667)
├── artifacts/
│   ├── bins_v10_4096.npy      # Frozen 4,096 bin edges (min width 0.001, outer ±1,000)
│   ├── clamp_v10.npy          # Frozen 2x85 claim clamp bounds (0.5%-99.5% prior range)
│   └── clamp_v10_targets.json # Target clamp bounds [-1000, 1000]
├── checkpoints/
│   ├── eventpfn_v2_s200001.pt # Pretrained EventPFN-V2 Seed 1 (40,000 steps, EMA, 175 MiB)
│   └── eventpfn_v2_s200002.pt # Pretrained EventPFN-V2 Seed 2 (40,000 steps, EMA, 175 MiB)
├── eventpfn/
│   ├── model.py               # EventPFN-V2 architecture, batching, causal guard, loss
│   ├── optim.py               # BatchedMuon, HybridOpt (Muon + AdamW), WSD schedule, EMA
│   ├── claims.py              # Bitemporal claim set & causal visibility
│   ├── derived.py             # Derived sources (last, drift, snaive, phase_mean, AR1, peers, BG)
│   ├── records.py             # 11-statistic rolling source/lead/selector error records
│   ├── memory.py              # Causal frame, 85-field encoding, memory & question tokens
│   ├── world.py               # Observer-prior world sampler & builder
│   ├── latent.py, parts.py, held.py, learners.py, bases.py, bands.py, panel.py, text.py, real.py
│   ├── manifest.py, steps.py, corpus.py, _helpers.py
│   ├── inference.py           # High-level claim set builder, checkpoint I/O, single/ensemble predict
│   └── scoring.py             # 99-quantile export, crps_fine, cov90, IS90, PIT KS, weekly bootstrap
├── train.py                   # Pretraining CLI (single-GPU / torchrun DDP)
├── finetune.py                # Coverage-constrained fine-tuning & refitting CLI
├── evaluate.py                # Frozen-weight / ensemble evaluation & source-removal CLI
└── verify.py                  # End-to-end verification suite
```

## Quick Start

```bash
pip install -r requirements.txt
python verify.py
```

`verify.py` verifies the frozen manifest digest (`639b1c889667`), exact parameter count (`45,916,352`), causal prefix-truncation invariance, a Muon + AdamW + `density_nll + twCRPS_10` pretraining step, 2-seed ensemble inference, and the fine-tuning & evaluation CLIs.

### Download Pretrained Weights (`v2.0`)

Download both pretrained 40,000-step EMA checkpoints (45.92M parameters, 175 MiB each) from the [v2.0 GitHub Release](https://github.com/naman-doshi/EventPFN/releases/tag/v2.0):

```bash
mkdir -p checkpoints
curl -L -o checkpoints/eventpfn_v2_s200001.pt \
  https://github.com/naman-doshi/EventPFN/releases/download/v2.0/eventpfn_v2_s200001.pt
curl -L -o checkpoints/eventpfn_v2_s200002.pt \
  https://github.com/naman-doshi/EventPFN/releases/download/v2.0/eventpfn_v2_s200002.pt
```

## Reproducing EventPFN-V2

### 1. Pretraining (Seeds 1 & 2)

```bash
# Full paper protocol (8x GPU DDP, 40,000 steps x batch 128 = 5.12M sequences per seed):
# Set EVENTPFN_CORPUS and EVENTPFN_BANK to include the 45% pre-2023 real-series corpus;
# otherwise training automatically runs on synthetic observer-prior worlds.
EVENTPFN_CORPUS=/path/to/corpus_v3.npz EVENTPFN_BANK=/path/to/bank_v3.npy \
  torchrun --nproc_per_node=8 train.py \
    --seed 200001 --steps 40000 --batch 128 --micro 16 \
    --opt muon --muon-lr 0.02 --lr 3e-4 --sched wsd --warm 1000 --wsd-decay-frac 0.20 \
    --ema 0.9995 --out runs/s200001

# Second independent seed:
EVENTPFN_CORPUS=/path/to/corpus_v3.npz EVENTPFN_BANK=/path/to/bank_v3.npy \
  torchrun --nproc_per_node=8 train.py \
    --seed 200002 --steps 40000 --batch 128 --micro 16 --out runs/s200002
```

### 2. Frozen-Weight Inference (Single Seed or 2-Seed Ensemble)

```bash
python evaluate.py runs/s200001/eventpfn_v2_final.pt,runs/s200002/eventpfn_v2_final.pt \
  --data panel.npz --split test --out preds_ens2.npz --source-removal
```

Or directly in Python:

```python
import numpy as np
import eventpfn as ep

net1, cfg, edges, _ = ep.load_model("runs/s200001/eventpfn_v2_final.pt")
net2, _, _, _ = ep.load_model("runs/s200002/eventpfn_v2_final.pt")

L = ep.build_claim_set(
    y=y, tday=tday, step=1/24.0,
    forecasts={
        "qlgbm": dict(loc=fc1_med, lo=fc1_05, hi=fc1_95),
        "chronos2": dict(loc=fc2_med, lo=fc2_05, hi=fc2_95),
        "operator": dict(loc=op_fc, issued=op_issued_row),
    },
    text_statements={"alerts": alert_list},  # optional
)
res = ep.predict([net1, net2], L, rows=np.arange(1000, 1200), horizon=1)
print(ep.summarize_predictions(res["y"], res["q"]))
```

### 3. Coverage-Constrained Fine-Tuning & Refitting

```bash
# Step 1: Select step count S on validation with cov90 in [0.86, 0.94]
python finetune.py runs/s200001/eventpfn_v2_final.pt \
  --data panel.npz --out runs/ft_val.pt \
  --lr 2e-5 --steps 3000 --cov-band 0.86,0.94

# Step 2: Refit from pretrained weights on train+val for the selected step count S
python finetune.py runs/s200001/eventpfn_v2_final.pt \
  --data panel.npz --out runs/ft_refit.pt \
  --lr 2e-5 --steps 3000 --refit --stop 700
```

## Panel `.npz` Schema (for `evaluate.py` and `finetune.py`)

| Key | Shape / Type | Description |
|---|---|---|
| `y` | `(K, N)` or `(N,)` float | Target series (`NaN` for missing) |
| `tday` | `(N,)` float | Days since `2019-12-30` (Monday) |
| `step` | scalar float | Native step in days (`1/24` hourly, `1.0` daily) |
| `fc_<name>_loc` | `(K, N)` or `(N,)` float | External forecast median for source `<name>` |
| `fc_<name>_lo`, `fc_<name>_hi` | optional `(K, N)` float | Optional 5% / 95% predictive band |
| `fc_<name>_issued` | optional `(K, N)` float | Optional issue time in claim set row coordinates (default: 1 row prior) |
| `text_json` | optional JSON string | Timed text claims `{stream: [{issued, a0, a1, size, direction, surprise, conf, content, role, thread}, ...]}` |
| `train_mask`, `val_mask`, `test_mask` | optional `(K, N)` bool | Chronological split masks (default: 60% / 20% / 20%) |
| `agg` | optional string | `"mean"` (default) or `"logmeanexp"` (log-variance targets) |
