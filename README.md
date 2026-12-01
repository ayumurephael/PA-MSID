# PA-MSID

**Prior-Anchored & DOF-Bounded MSID** estimates a direct-fault probability for each observed channel and a system anomaly probability for each time point in an offline window. Each of eight independent layers learns channel-local temporal features and fits an anchored lagged model with grouped innovations. The ridge scale is set by the energy of the valid design. Five differentiable FISTA steps form the deployed operator. The conditional residual trace bound does not imply that a weak physical intervention will produce a nonzero innovation.

## Model and inference

`pa_msid/model.py` implements the corrected 24-to-256 patch projection, causal channel-independent temporal attention, the zero-preserving diagnostic stream, and both SRSA256 task heads. `pa_msid/solver.py` constructs true lagged designs with per-target supports, calibrates the gated same-coordinate prior, solves the smaller primal/dual SPD system and recovers the final coefficients. The two streams have width 256. The readouts operate at width 512. The default architecture has **24,787,650** trainable parameters. Exact tiling and activation checkpointing bound temporary storage. [Configuration and training contract](docs/METHOD_CONFIG.json)

For wide windows with many distinct missingness patterns, the primal solver reuses per-patch Gram matrices. It sums only the patches present in each target's real equation set and preserves that target's own ridge, prior, five proximal updates and coefficient refit. Automatic routing uses the general solver for dual systems or when the per-head FP32 Gram workspace exceeds 256 MiB. `tests/test_fragmented.py` checks both paths against an independent FP64 reference and checks their gradients.

```python
from pa_msid.config import ModelConfig
from pa_msid.model import PAMSID
import torch

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
model = PAMSID(ModelConfig(**checkpoint["model_config"])).eval()
model.load_state_dict(checkpoint["model"], strict=True)
torch.set_float32_matmul_precision("highest")
with torch.inference_mode():
    output = model(values, observed, time, channel_valid, row_valid)
    root = torch.where(output["root_valid"], output["root_logits"].sigmoid(), 0.0)
    anomaly = torch.where(output["anomaly_valid"], output["anomaly_logits"].sigmoid(), 0.0)
```

The batch uses float normalized `values[B,T,C]`, boolean `observed[B,T,C]`, physical `time[B,T]`, `channel_valid[B,C]` and right-padded `row_valid[B,T]`. Missing physical rows and missing observations have different meanings. Inputs to the model contain no labels or graph. Supply time in acquisition ticks or configure a fixed `clock_tick` in the time units of the data. The predictor implements the released normalization, overlap and no-evidence policies.

## Source data and verified training pairs

Install the editable package with `pip install -e '.[test,replay]'`. Training also requires the frozen source generator that provides `sster_data`, its compatible numerical environment, and the published SSTER `round1-1680k-v1` corpus. The generator is a separate project. [Data-Generator](https://github.com/ayumurephael/Data-Generator)

Set `CORPUS` to the release containing `train`, `validation` and `test`. The training split must include the signed-off manifests, receipts, private replay archives, public shards, and frozen plans used to reproduce its factual data. Set `PAIR_CACHE` to a writable directory on a disk with room for the health companions. Use the source generator from the release with its recorded package versions. Set `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1` before starting the interpreter. Some published samples require the original float64 CUDA GP generation backend to reproduce the released float32 observations exactly. In the distributed trainer, `PA_REPLAY_DEVICES=cpu,cuda:local` retries on the rank's own CUDA device. For a standalone cache builder, use an explicit device such as `cpu,cuda:0`.

The reader verifies source archive fingerprints, regenerates the factual inputs and targets exactly, maps the clean path onto the identical clock, prefix statistics, channel order and measurement mask, and atomically caches the verified companion. An unavailable or inequivalent replay is an error. Fault windows are paired on demand. Naturally healthy anchors contribute once. To warm an explicit set of indices using the same reader:

```bash
PA_REPLAY_DEVICES=cpu,cuda:0 python -m pa_msid.pairs \
    --split "$CORPUS/train" --cache "$PAIR_CACHE" --indices 240001 960003
```

## Training, recovery and model selection

```bash
export OUTPUT=/path/to/experiment/checkpoints/seed-17
export PA_REPLAY_DEVICES=cpu,cuda:local
bash scripts/train-six-gpu.sh
# After the previous process has stopped, resume the last complete snapshot.
bash scripts/train-six-gpu.sh --resume
```

The recipe runs **30,000 optimizer updates** with 6 ranks, one factual window per rank per microbatch and four accumulation microbatches (global batch 24). AdamW warms up over 3,000 updates to 0.0003 and decays to 0.00003. Loss is factual RCA BCE + point BCE + 0.1 × healthy innovation MSE + 0.1 × supported paired-coefficient MSE. Each term uses its own global denominator across the entire update. Validation and inference operate on single factual windows. Training uses verified healthy companions only on the source split.

Recoverable snapshots are written every 1,000 steps. Full selection at 8k, 16k, 24k and 30k uses the arithmetic mean of rankable-window root mAP and pooled point AP, with earlier checkpoints winning exact ties. The selected weights are calibrated on the independent calibration half and evaluated on the synthetic test split. `run.json`, `step-*.pt`, `latest.pt`, `best.pt`, `selection-*.json`, `calibration.json`, `synthetic-test.json` and `complete.json` record the run. Keep model weights, source, dataset manifests, pair protocol and the optimizer/sampling contract together when resuming.

## Shared-preconditioner experiments

`--solver-kind shared_huber` fits the same penalized Huber objective on each target's actual equations, using a single factor per head, decomposition layer, window and factual/healthy view. Each target keeps its own prior and ridge. The shared factor uses the union of usable patches and the largest target ridge. The smaller primal or dual system is chosen at runtime. Five accelerated updates return the last extrapolated-residual group shrinkage and its accompanying coefficient update. On a common equation support this reproduces the original finite-step outputs. Different supports can give different five-step outputs.

All eight temporal blocks execute in each variant. `--decomposition-layers 2,4,6,8` or `--decomposition-layers 4,8` selects the blocks that add innovations to the diagnostic stream. Both structural losses are normalized over the selected blocks. Existing checkpoints use the original solver on all layers by default. An optimized architecture needs its own output directory and training contract.

```bash
# Use separate checkpoint directories for the two training processes.
OUTPUT=/path/to/shared4 bash scripts/train-shared-six-gpu.sh shared4
OUTPUT=/path/to/shared2 bash scripts/train-shared-six-gpu.sh shared2
# Inspect the six-rank plan, or append --resume to a training command above.
bash scripts/train-shared-six-gpu.sh shared2 --print-plan
# Six-rank paired timing trial, without writing checkpoints.
torchrun --standalone --nproc_per_node=6 scripts/benchmark_optimization.py \
    --variant shared2 --dataset "$CORPUS" --pair-cache "$PAIR_CACHE" \
    --warmup-steps 1 --steps 6 --output /path/to/study/shared2.jsonl
# Independent FP64 joint-objective certificates on small problems.
PYTHONPATH=. python scripts/audit_shared_objective.py --output /path/to/study/objective.json
```

## Testing and external evaluation

```bash
python -m pytest -q
python scripts/audit_solver.py --device cpu
torchrun --standalone --nproc_per_node=6 scripts/preflight.py
```

To verify all 48 released smoke pairs, set `PA_SMOKE_TRAIN` to the smoke training split with the corresponding generator importable. The GPU preflight runs actual DDP forward, backward and optimizer updates including paired terms and worst-width missingness. Use a fresh interpreter with the repository on `PYTHONPATH` or install the editable package before running scripts.

For the frozen benchmark platform, pass this checkout as `--model-code` with its selected PA-MSID checkpoint. This dispatches the TSB-AD U/M and TimeRCD protocols, full industrial records, direct-target RCA panels, and paper-specific extensions to their existing evaluators. Protocol-specific thresholds, eligibility, window aggregation and candidate ledgers are kept in their original scoring units.

```bash
RESEARCH_PLATFORM="$PLATFORM" python -m shifted_attention.evaluation.platform --model-api --model-code "$MODEL_CODE" \
    --checkpoint "$OUTPUT/best.pt" --suite all --device cuda --output "$EVAL_OUT"
```

`shifted_attention/` is the compatibility namespace expected by the existing evaluation platform. The model and four-term trainer live in `pa_msid/`. Benchmark data, private replay records and checkpoint files remain external to this repository.
