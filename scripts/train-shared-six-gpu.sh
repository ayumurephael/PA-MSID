#!/usr/bin/env bash
set -euo pipefail
usage() { echo "Usage: bash scripts/train-shared-six-gpu.sh {shared4|shared2} [--resume|--print-plan]" >&2; exit 2; }
[[ $# -ge 1 && $# -le 2 ]] || usage
case "$1" in
    shared4) layers=2,4,6,8 ;;
    shared2) layers=4,8 ;;
    *) usage ;;
esac
shift
if [[ $# -eq 1 && "$1" != --resume && "$1" != --print-plan ]]; then usage; fi
export PA_WORKERS=2 PA_REPLAY_DEVICES=cpu,cuda:local
exec bash "$(dirname "$0")/train-six-gpu.sh" "$@" \
    --seed 17 --balance-ranks --solver-kind shared_huber --decomposition-layers "$layers"
