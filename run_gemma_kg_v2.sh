#!/usr/bin/env bash
set -u
case "${1:-}" in
  pilot) sample=5; workers=8;;
  full) sample=all; workers=8;;
  *) echo 'Usage: bash run_gemma_kg_v2.sh pilot|full' >&2; exit 2;;
esac
for archive in kbs_byokg_original kbs_kgrag_original; do
  [[ -f "$archive/SHA256_MANIFEST.json" ]] || { echo "Missing archive $archive" >&2; exit 1; }
done
mkdir -p logs/gemma
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -c 'from kbs_gemma_kg_support import model_check; from kbs_gemma_byokg_budget import count_tokens; model_check(); print("TOKENIZER CHECK",count_tokens([{"role":"user","content":"Return JSON."}]))' || exit 1
common=(--sample "$sample" --workers "$workers" --batch 48 --execute)
run_byokg() {
  python -u kbs_gemma_byokg_eventstoryline_budget_local.py "${common[@]}" &&
  python -u kbs_gemma_byokg_fincausal_budget_local.py "${common[@]}" &&
  python -u kbs_gemma_byokg_remaining_budget_local.py --datasets all "${common[@]}"
}
run_kg() {
  python -u kbs_gemma_community_triple_local.py --datasets all --methods "$1" "${common[@]}" --output-root "results/kbs_gemma_local_v1/${1}_3shot_native/out4096"
}
( flock -n 9 || exit 1; run_byokg ) 9>logs/gemma/.byokg.lock > "logs/gemma/byokg_budget_${1}.log" 2>&1 & p1=$!
if [[ "$1" == pilot ]]; then
  wait "$p1"; rc=$?; echo "BYOKG pilot exit: $rc"; exit "$rc"
fi
( flock -n 9 || exit 1; run_kg community ) 9>logs/gemma/.community.lock > logs/gemma/community_full.log 2>&1 & p2=$!
( flock -n 9 || exit 1; run_kg triple ) 9>logs/gemma/.triple.lock > logs/gemma/triple_full.log 2>&1 & p3=$!
rc=0
for pid in "$p1" "$p2" "$p3"; do
  wait "$pid"; code=$?; echo "Process $pid exit: $code"; if (( code != 0 )); then rc=1; fi
done
exit "$rc"
