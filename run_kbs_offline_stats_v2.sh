#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python kbs_offline_stats.py --stage selftest
python -u kbs_offline_stats.py --repo "$PWD" --out results/kbs_offline_stats_v2 "$@"
