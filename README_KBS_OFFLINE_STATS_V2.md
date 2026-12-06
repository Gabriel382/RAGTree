# KBS offline statistics v2 (reconstructed repair)

Extract into the ragtree repository root. Activate the existing virtual environment, then:

```bash
python kbs_offline_stats.py --stage selftest
bash run_kbs_offline_stats_v2.sh --stage all
```

NumPy is required; Matplotlib is optional (plots). The run is offline: no model inference, API credentials, model server or network is required. Existing prediction inputs and v1 results are not overwritten. New output: `results/kbs_offline_stats_v2/`.

## Changes

- Retain the exact 102 v1 source selections by default. Validate each original prediction fingerprint against the supplied v1 candidate inventory. No silent replacement if a pinned source fails validation.
- Discover all five GPT-OSS `data/processed/{dataset}.cot.vllm.jsonl` files. Require full population and agreement with the historical F1 fingerprint; matching score alone does not establish model provenance.
- Recover archived synthetic IDs using exact saved source content, checked gold and one-to-one coverage; accept exact canonical source hashes where available. Reject ambiguous duplicate identities, missing evidence and reuse of a source row. Never match unknown IDs by row order or gold alone.
- Recognize historical CausalBank and MAVEN notebook GrowlRAG paths; prefer notebook runs over generic journal runs. Fincausal journal candidates are eligible if uniquely validated, not selected by maximizing F1.
- For DocRED GPT-OSS OG-RAG, explicitly select the historical alias-corrected export (the launcher documents this offline-only correction); report the scoring policy.
- For DocRED GPT-OSS MARAG, use the historical `asym_16_8_4/holdout_915/predictions.jsonl`, check `protocol.json` and `selected.json` against the deterministic 3-demonstration/80-tune/915-holdout split and locked winner. Never merge tuning predictions into the final evaluation. Require matching historical F1. Comparisons use shared documents; same_population is false against the full dev set. The main table and cross-dataset averages are descriptive mixed-population values, not controlled rankings.
- Supplementary analysis unchanged from v1 (246 historical conditions previously validated). Retain document-cluster bootstrap, paired permutations and Holm adjustment.

## Inspect output

`analysis_status.json`, `main_inventory.csv`, `main_candidate_errors.csv`, `main_candidates.csv`, `selected_sources.json`, `main_metrics.csv`, `main_comparisons.csv`, `main_table_percent.csv`, plus the original supplemental reports and plots. Missing or ambiguous conditions are reported; no predictions are invented. The package does not promise 120/120 before checking the actual server data. If a candidate cannot be aligned, inspect the errors rather than rerunning inference.

The uploaded repair input included historical scripts, paths and v1 outputs, but not actual predictions or preprocessed datasets. Local self-tests cover synthetic archive matching and holdout validation; a full run must be executed in the existing repository. The 102 pinned sources and 246 historical supplement conditions are counts from v1, not a fresh end-to-end verification.

For a quick offline main-only run with minimum permitted resamples (diagnostic, not paper-ready):

```bash
bash run_kbs_offline_stats_v2.sh --stage main --bootstrap 100 --permutations 100
```

Run the default 2,000 bootstrap and 10,000 permutation replicates for final analysis. Optional `--selection PATH` replaces the default source-selection manifest; do not use it to pick the highest score. Use a separate `--out results/kbs_offline_stats_v2_diagnostic` for diagnostics.
