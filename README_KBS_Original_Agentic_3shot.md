# ARAG + SimpleAgenticRAG — original notebook parity (*)

Independent patch for the ten remaining agentic method/dataset cells. Extract at the root of `~/git/postdoc/ragtree`. Nothing in the active `ragtree/`, `scripts/`, `configs/`, `data/` or previous `results/` is modified. The new runner imports the isolated `kbs_agentic_original/` archive, whose 132 files are byte-identical to the selected files in the supplied `RAGTree-xquality.zip`; their SHA-256 values are checked at launch.

## Run

```bash
source ~/.config/ragtree/openrouter.env
python -u kbs_original_agentic_3shot_openrouter.py --methods all --datasets all --sample 20 --workers 12 --batch 48
python -u kbs_original_agentic_3shot_openrouter.py --methods all --datasets all --sample 20 --workers 12 --batch 48 --execute
python -u kbs_original_agentic_3shot_openrouter.py --methods all --datasets all --sample all --workers 12 --batch 48 --execute
```

The first command is read-only preflight with respect to the datasets/models/previous results; it creates a campaign directory and lock but no API requests. The second runs a smoke test of the first twenty evaluation rows per cell (not a representative performance estimate). The third resumes the same campaign, reusing those records. Methods run sequentially, with 12 document workers and batches of 48. Expected full evaluation size: 7,004 rows per method, 14,008 predictions/LLM calls before retries. You can run just `--methods simple` or `--methods arag`, and choose comma-separated dataset keys. Re-run the exact same command after an interruption. If the command reports a protocol mismatch, do not delete the old results without checking why it changed.

## Historical source and fidelity

Source: `tests/processing/agentic.ipynb`, cells below (zero-based), `scripts/run_agentic_hybrid_relations.py`, `scripts/run_langgraph_agentic_simple_relations.py`, both corresponding strategy classes, `scripts/run_agentic_runtime_co2_n_docs.py` (maps display names), and `configs/default.yaml`. No optimizer or tuning is run. `ARAG` here is **agentic_hybrid**, not the separate `langgraph_agentic_hybrid` experiment in the notebook's DocRED section.

| Dataset | Evaluation filter | Expected rows | ARAG cell | Simple cell | Ontology for ARAG | KG source type / limit |
|---|---|---:|---:|---:|---|---|
| eventstoryline | all | 443 | 22 | 25 | owltime | full / 10 |
| fincausal | all | 967 | 31 | 34 | fibocoreplus | train.csv / None |
| docred_causal | dev | 998 | 10 | 7 | docredontology | train_annotated / None |
| causalbank | all | 1080 | 49 | 52 | wordnetfull | resulted_from / None |
| maven_ere | all | 3516 | 40 | 43 | EventKG | train / None |

Both methods: notebook uses `--shot-num 3 --shot-doc-types all`; the original first-three collector is reused, skip=0, no limit, with nonempty relation dictionaries, full native example serialization and no substitutions. These are three labelled **rows**, not necessarily distinct IDs. The full historical population is preserved, including possible demonstration/source overlap. Separate exclusion metrics are reported. The original per-document schema helper uses gold relation dictionary keys on non-DocRED datasets; DocRED uses the original augmentation with all labels from `rel_info.json`, with the original relation keys included. This is a historical-style protocol, not proof of leakage-free generalization. No aliases or altered endpoint filtering are applied.

ARAG: original class `AgenticHybridRelationStrategy`, one LLM call per doc, `kg_max_triples=40`, structured ontology fragment enabled, TTL rendering disabled, max properties=120, max classes=200, candidates, unrestricted properties enabled. Original KG loader retained even when the artifact's format yields no per-document triples; preflight logs actual coverage. No new graph retrieval or corrected KG algorithm is introduced. Existing KG is reconstructed from the original builder for verification; the original artifact is not rewritten. Existing ontology links and TTL are hashed and reused. The ontology metadata contains an original timestamp and may contain unordered sets; the first generated prompt is saved for exact resumption.

SimpleAgenticRAG: original `LangGraphAgenticSimpleRelationStrategy`, rule planner, depth=1, minimal verbosity, Wikipedia and Wikidata enabled, 3-second timeout each, 1,500-character limits each, top-k=2 each; max_llm_calls=2 (notebook). The actual graph contains one LLM extraction node and no LLM planning call; expected actual count is one per row. The original shared per-query caches are retained across parallel instances within a cell, and individual retrieved contexts are saved for resumption. Online retrieval can fail or change over time, as in the original implementation; empty contexts are reported and not silently replaced by alternate retrieval.

Both methods use the `agentic_hybrid_docre` system prompt (the original Simple launcher falls back because the archive has no `agentic_simple` config). The YAML vLLM section specifies `openai/gpt-oss-20b`, temperature=0 and max_tokens=1024, but the archived `BaseRelationStrategy._call_llm` calls `chat(messages)` with no generation kwargs and the original VLLMClient does not inject them. Thus the original HTTP request did **not** contain either `temperature` or `max_tokens`; the historical effective server generation defaults cannot be reconstructed from that YAML. The new OpenRouter request explicitly specifies temperature=0 (as in the previous (*) campaigns), model `openai/gpt-oss-20b`, provider order CoreWeave then DeepInfra with fallbacks, and omits `max_tokens` and reasoning effort rather than introducing a cap absent from the original transport. OpenRouter/provider defaults can differ from vLLM, including output length, so this is not bit-for-bit reproduction. Actual usage, provider, finish reason, and raw response are saved. Cost may vary significantly; check smoke-test consumption before proceeding to full run. No artificial substitution of reasoning text for missing `content` is used (original client reads `message.content` only).

## Reports and checkpoints

New root: `results/kbs_provider_ab/original_agentic_3shot_v1/`.

- `summary_sample_20_completed.json` and `summary_all_completed.json` aggregate completed cells; each cell is written as soon as its run finishes.
- `<dataset>/<simple|arag>/protocol.json`: archive/runner and input hashes, notebook cell, demo hashes, settings, transport, schema and normalization policy.
- `rows/<index>-<rowhash>/`: raw context, request, response, record. Row index prevents duplicate IDs from colliding. Successful API responses are saved before evaluation, so a failed final record can resume without another request. A network timeout before the response is saved can still require a new billable attempt.
- `eval_<N>/predictions.jsonl`, `metrics.json`, `per_document.json`: predictions, exact original official evaluator (ignore `null`), per-relation and per-document counts, usage/cost and missing usage fields, provider, truncation, parse failure, empty responses, context availability, elapsed times and a demo/source-excluded subset. Exclusion is descriptive and does not change primary historical-population evaluation. Different methods may have used different demos/normalizations in prior runs, so ranking alone does not establish significance.
- Parallel execution uses a campaign lock and atomic writes. Transient HTTP/network failures retried up to five attempts; persistent errors stop the current campaign so missing predictions cannot be silently scored as successes. Original parser failures are recorded and scored according to the original behavior (empty predictions).

## Validation performed locally

`python test_agentic_patch.py` ran offline on synthetic fixtures for all ten method/dataset combinations, including repeated document IDs and the full DocRED schema. It exercised the archived prompt assembly, strategies, KG builder and ontology retrieval, original evaluator, three-shot collector, dry run without API calls, pilot-to-full cache reuse, complete-run resume, and reconstruction of a missing final record from the saved API response. Simulated responses and external Wikipedia/Wikidata retrieval were used. A linear StateGraph test substitute executed the original Simple graph nodes and edges because the build environment does not have LangGraph installed. These are software integration tests, not benchmark scores; `TEST_LOG.txt` contains the results. Actual LangGraph compilation, full input artifacts and live requests will be checked on the user's server. No benchmark or network calls were made here. This patch needs the existing server Python dependencies (`langgraph`, `rdflib`, `requests`, `PyYAML`, `tqdm`) and original local data artifacts.
