#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode="${1:-pilot}"
workers="${WORKERS:-12}"
port="${PORT:-8001}"
mkdir -p logs/gemma
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
run() {
  local stage="$1" datasets="$2" sample="$3"
  python -u kbs_gemma_supplement_local.py \
    --stage "$stage" --datasets "$datasets" --sample "$sample" \
    --port "$port" --workers "$workers" --batch 48 --output-tokens 4096 --execute \
    2>&1 | tee -a "logs/gemma/supp_${mode}_${stage}.log"
}
case "$mode" in
  pilot)
    run all eventstoryline,docred_causal,maven_ere 5
    ;;
  full)
    for stage in k budget seeds prompts; do
      case "$stage" in
        k|budget) run "$stage" eventstoryline,docred_causal,maven_ere 100 ;;
        seeds|prompts) run "$stage" eventstoryline,docred_causal 50 ;;
      esac
    done
    ;;
  *) echo "Usage: $0 pilot|full" >&2; exit 2 ;;
esac
printf '\nGEMMA SUPPLEMENT %s COMPLETE\n' "$mode"
