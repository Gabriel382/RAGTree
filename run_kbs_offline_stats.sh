#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
python -u kbs_offline_stats.py --stage selftest
python -u kbs_offline_stats.py --stage all "$@" 2>&1 | tee logs/kbs_offline_stats.log
