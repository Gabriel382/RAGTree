# GPT-OSS-20B — local controlled supplementary experiments

Run in the existing RAGTree repository root, using the existing postdocvenv. The archive is isolated and SHA-256 verified; the installed repository, OpenRouter results and earlier patches are not modified. The only inference endpoint is `http://127.0.0.1:8000/v1/chat/completions`, with proxies and redirects disabled. Token counting is via local vLLM `/tokenize`. FAISS and BAAI/bge-m3 retrieval run on CPU with Hugging Face offline mode, using the original cached model and indices. The server must already serve `openai/gpt-oss-20b`; no model is downloaded or started. No OpenRouter key is needed.

## Design

Default: EventStoryLine, DocRED and MAVEN-ERE; 100 distinct document IDs per dataset, deterministic hash selection with fixed seed. Exclude all IDs used for the selected three demonstrations or source rows of the historical KG, using its recorded source recipe and row count. The existing KG index provenance is not cryptographically proven by source metadata; hashes of the files actually used are stored. No claim that these samples are untouched by all previous tuning. The full primary benchmark is kept separate. Optional `--datasets all` adds FinCausal and CausalBank. Changing sample size creates a separate campaign directory.

- `k`: OG-RAG candidate limit 1,3,6; Chunk-O-RAG top chunks 1,5,12,20; CommunityRAG top sentences 1,3,5,10 (3 communities fixed). Original stored link candidates can be fewer than requested. The real k semantics differ by method. CommunityRAG's native pruning may change its displayed relation schema with retrieved evidence; record it. Reference settings 6/12/3 follow the original notebook/config, not a purported universal k=5.
- `budget`: ICL, OG-RAG, Chunk-O-RAG, CommunityRAG, ARAG (native one-call hybrid). On each document, shared total input ceilings = maximum native no-retrieval input length among these methods + 512 or + 1024 tokens, limited further by the server's context window minus 4096 generation tokens. Only retrieval blocks can be trimmed (proportional text prefixes); document, demonstrations, schema and instructions are preserved. Actual prompt tokens and truncation are recorded. Native formatting differs, so actual token use may be lower than the ceiling; this is a matched maximum budget, not identical realized token lengths. CommunityRAG's pruned schema remains frozen when trimming its evidence. ICL has no retrieved evidence.
- `seeds`: all five methods, seeds 42/43/44, fixed temperature 0.2 (nonzero, to measure sampling variability).
- `prompts`: all five methods, native system prompt plus two prespecified instructions; temperature 0, seed 42. Same retrieval and examples across variants.
- All phases: same model, explicit `reasoning_effort=low`, max output tokens 4096, seed 42 and temperature 0 except the seed study. These are new controlled supplementary settings, not exact replays of provider-default/uncapped main experiments. DocRED uses the augmented schema across all controlled methods; other datasets use the original per-document gold-key schema (oracle restriction, must be disclosed). Native scores plus separate unambiguous P-code alias correction for DocRED are retained. The ICL native parser already resolves aliases. ARAG's historical KG loader may return no usable triples; counts are logged. Triple KG-RAG not selected for this supplementary panel because its archived retriever expects tuple edges while the graph store provides Edge dataclasses. Original source and prior results remain unchanged.

## Run

```
python -u kbs_gptoss_supplement_local.py --stage all --sample 5
python -u kbs_gptoss_supplement_local.py --stage all --sample 5 --workers 12 --batch 48 --execute
```

First command audits files/populations only; second is a small real local smoke/pilot. Check errors, prompt/output tokens, finish reasons and `skips_all.json`. Then:

```
for stage in k budget seeds prompts; do
  python -u kbs_gptoss_supplement_local.py --stage "$stage" --sample 100 --workers 12 --batch 48 --execute || break
done
```

Alternative one command `--stage all --sample 100 --workers 12 --batch 48 --execute`. There are 51 condition slots per dataset per sampled document (15,300 for 3×100), fewer actual LLM calls due to exact request deduplication (including across phases). Start with `--sample 50` instead if time is restrictive; choose sample size before examining final scores. A sample of 100 is not guaranteed sufficient for narrow confidence intervals. The four phases share frozen prompts and cached responses in the same sample directory. The pilot has separate checkpoints. Resume by rerunning exactly the same command. Successful responses saved atomically; stop at batch errors, no silent fallback to other provider. If input without retrieval exceeds max context minus generation cap, report and stop before sending that dataset's inference requests. Do not silently drop docs. You may explicitly increase context on the authorized local server or set a different `--output-tokens` (new protocol folder).

## Outputs

`results/kbs_gptoss_supp_local_v1/n100_out4096/<dataset>/` includes population (hashes, selected indices and IDs), frozen native messages, raw request/response files, per-condition predictions and raw-vs-final pair counts, finish status, parsing, usage, retrieval and inference times, per-relation metrics, native and alias F1, document bootstrap CIs (2,000 replicates), paired bootstrap deltas (within each method, and budget vs ICL), seed/prompt mean and sample SD. Times summed per document are not parallel wall-clock time; indexing cost and full-benchmark latency must be analyzed separately. Pair diagnostics measure output/parser symptoms, not proof of causal attribution. CIs exploratory; multiplicity correction and full-benchmark paired analysis are separate offline work. `summary_<stage>.json` contains results; distinct stages accumulate without replacing one another.

## Validation and limitations

Tested with the archived real formatting, scoring and native parsing code, mock retrieval and mock local API/tokenizer, 2 synthetic documents; all four phases and checkpoint reuse verified. Real embeddings, FAISS, vLLM response semantics, local model throughput and the actual server datasets are NOT testable in this container. The dry run and real pilot are required. No statistical result is manufactured. The chosen design is representative rather than an exhaustive factorial sweep of all twelve methods and all five datasets. The editor also asks for budget-matched multi-model evaluation: repeat at least the budget phase with the second backbone under the same sampled IDs and ceiling definition, reporting realized token usage and model-specific tokenization.
