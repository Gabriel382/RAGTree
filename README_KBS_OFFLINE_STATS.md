# KBS: offline benchmark statistics (GPT-OSS + Gemma)

Extract into the repository root (`~/git/postdoc/ragtree`) with the existing results and preprocessed datasets. The package requires Python 3 and NumPy; Matplotlib is optional for vector PDF figures. No LLM, embedding, HTTP, or other network requests are made. All writes are under a dedicated `results/kbs_offline_stats_v1` directory (and the wrapper log). Original predictions, checkpoints, and run metadata are unchanged.

```bash
python kbs_offline_stats.py --stage selftest
bash run_kbs_offline_stats.sh
```

Defaults: 2,000 document-cluster bootstrap replicates, 10,000 paired permutation draws, reproducible random seeds, Holm adjustment over the full main-comparison family and separately over the supplementary-comparison family. Confidence intervals are unadjusted percentile intervals. In paired tests, the common document IDs must have the same gold multiset; different full populations are explicitly flagged. Duplicate rows of the same ID are clustered. P-values are two-sided Monte Carlo paired-swap tests with a plus-one correction. These quantify uncertainty conditional on the saved predictions and evaluation population; they do not capture training or generation stochasticity. Historical KG overlap means results must not be interpreted as independent held-out estimates. The supplementary experiment is a historical-protocol replication, not a validation of repaired Gemma ontology retrieval. Equal token ceilings are not proof of equal information or realized context length.

## Outputs

- `analysis_status.json`: coverage and warnings.
- `main_inventory.csv`, `main_candidates.csv`, `main_candidate_errors.csv`, `selected_sources.json`: run provenance and missing/ambiguous cells. Main discovery scans the historical result roots, validates full expected gold multisets, and uses established final-run locations and known logged scores as identity fingerprints. It never selects the highest F1. Candidate paths and fingerprints must be verified before publication. A source schema not recognized by the reader is flagged rather than inferred. Explicit selection is supported: copy `selected_sources.json` to a separate file, add/change a key like `gptoss/docred_causal/marag` with the exact candidate source relative to repo, and rerun with `--selection /path/to/your_selection.json`. If a needed export is not recognized or doesn't reproduce the historical score, report the error and add a source adapter rather than silently substitute a different run.
- `main_metrics.csv`, `main_per_document.csv`, `main_per_relation.csv`, `main_density.csv`, `main_cross_sentence.csv`, `dataset_properties.csv`: native saved prediction evaluation, micro P/R/F1, macro across observed relation labels, CIs, density and sentence-distance strata. Cross-sentence-only = both endpoint sentence sets are known and disjoint; multiple mentions in a shared sentence are classified as same-sentence-possible. Missing sentence metadata is not inferred.
- `main_comparisons.csv`, `main_rankings.csv`: paired comparisons, Holm adjustment, descriptive Spearman ranking correlation on common methods.
- `supplement_metrics.csv`, `supplement_per_relation.csv`, `supplement_density.csv`, `supplement_comparisons.csv`, `supplement_variability.csv`, `supplement_errors.csv`: all 246 planned historical conditions, plus a separate common ICL-normalization analysis. Both model population manifests must match. Historical predictions/counts are checked; original and normalized policies remain separate. Only a single complete outer Markdown JSON fence is removed, with archived baseline alias/structure rules, no guessing missing/truncated JSON. ICL correction is applied to both models, and scored separately. Non-ICL predictions are unchanged. Seeds and prompt variability use sample SD; paired tests are exploratory. `icl_fence_audit.csv` documents every recovery by condition.
- `main_resources.csv`, `supplement_resources.csv`, `supplement_unique_execution.csv`: observed saved usage, coverage, parse and finish diagnostics, summed recorded durations. Supplementary condition usage may reuse the same requests; unique execution table counts response checkpoints once per sample root/dataset. Missing usage remains missing, not zero. These are not a full provider invoice or wall-clock/indexing-cost reconstruction; absent measurements must be recovered from historical logs or instrumentation. Some main outputs store diagnostics separately from the prediction rows and may therefore require a subsequent source-specific audit.
- `main_table_percent.csv`, `main_table.tex`, optional `main_*.pdf/png`, `k_*.pdf`: draft tables and figures. Scores in analysis CSVs are fractions (0–1) unless a field explicitly says percent. Blank/unavailable cells must not be treated as zeros.

To package the output (does not include raw API responses or prompts):

```bash
tar -czf KBS_Offline_Stats_Results.tar.gz results/kbs_offline_stats_v1
```

Validation: Python compilation, shell syntax, unit tests (fence removal, exact alias mapping, clustering, paired tests, Holm, sentence strata, known paths), synthetic end-to-end checkpoint test for both models and complete main-source fixture. The actual full server result tree has not been available to the package author. Main source inventory and recorded metric matches are required before treating the analysis as complete.
