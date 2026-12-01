#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
recipe=(--steps 30000 --global-batch 24 --microbatch 1 --warmup 3000
        --interval 8000 --recovery-interval 1000 --eval-batch 2 --workers "${PA_WORKERS:-2}")
if [[ "${1:-}" == --print-plan ]]; then
    shift
    export WORLD_SIZE=6
    exec python3 -m pa_msid.train --print-plan "${recipe[@]}" "$@"
fi
: "${CORPUS:?set CORPUS to the train/validation/test release root}"
: "${PAIR_CACHE:?set PAIR_CACHE to a writable cache dedicated to this generator release}"
: "${OUTPUT:?set OUTPUT to the checkpoint directory for this experiment}"
mkdir -p "$OUTPUT" "$PAIR_CACHE"
exec flock -n "$OUTPUT/.training.lock" python3 -m torch.distributed.run --standalone \
    --nproc_per_node=6 -m pa_msid.train \
    --dataset "$CORPUS" --pair-cache "$PAIR_CACHE" --output "$OUTPUT" \
    "${recipe[@]}" "$@"
