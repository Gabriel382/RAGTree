# (*) BYOKG-RAG, FinCausal — original algorithm + 3 examples + OpenRouter

## Why FinCausal?

The submitted KBS manuscript, Table 9, reports **BYOKG-RAG's maximum historical micro-F1 on FinCausal: 97.66%** (precision 98.68%, recall 96.66%). MAVEN-ERE scored 78.87%; EventStoryLine scored 11.89%. This package tests the highest-scoring dataset **for BYOKG-RAG**, and does not claim to reproduce the historical model-serving defaults exactly.

## Original notebook protocol verified

From the bundled original `tests/processing/kg.ipynb`:

```bash
python scripts/build_kg_from_preprocessed.py \
  --dataset-key fincausal --doc-types train.csv --skip 0

python scripts/run_kg_rag_relations.py \
  --dataset-key fincausal --backend vllm --doc-type-filter all \
  --kg-path data/kg/fincausal__types=train.csv_skip=0_limit=None__kg.json

python scripts/eval_relations.py \
  --dataset-key fincausal --method kg_rag --backend vllm --doc-type all
```

The original KG builder reads **every `train.csv` row**, adds entity nodes and **GOLD-labelled** relation edges, and serializes an original `LocalGraphStore`. The BYOKG-RAG strategy uses **one hop and up to 200 triples**, the original source prompt, original parser and original evaluator. The historical notebook does **not** pass examples to BYOKG-RAG.

The experiment is an **explicit three-shot extension** as requested, not an exact replication of zero-shot historical calls. Three labeled **rows** are selected using the same deterministic greedy label-coverage procedure as our OG-RAG/Chunk-O-RAG implementation. FinCausal may have multiple labeled rows sharing one `document_id`; this is printed in preflight, not silently suppressed.

## Package contents

- `kbs_original_byokg_3shot_fincausal_openrouter.py` — main runner, no network unless `--execute`.
- `kbs_byokg_original/` — SHA-256 verified archive of 138 original repository files, including the original `kg.ipynb`, strategy, retriever, graph builder, loader, config and evaluator.
- `README_BYOKG_Original_3shot_FinCausal.md` — these instructions.

The original installed repository files and original KG are **never overwritten**. Existing KG content is independently reconstructed in memory using the verified original builder; any mismatch aborts before paid calls. If the original KG is missing, the explicitly requested `--build-original-kg` option creates it using the archived builder and never overwrites an existing KG.

## 1. Transfer and extract

**Windows PowerShell:**

```powershell
scp -i "$HOME\.ssh\id_ed25519_server2" `
  "$HOME\Downloads\KBS_BYOKG_Original_3shot_FinCausal_VERIFIED.zip" `
  galencarmedeiro@192.168.20.15:~/git/postdoc/ragtree/
```

**Linux:**

```bash
cd ~/git/postdoc/ragtree
python -m zipfile -e KBS_BYOKG_Original_3shot_FinCausal_VERIFIED.zip .
```

## 2. Original KG (free)

```bash
ls 'data/kg/fincausal__types=train.csv_skip=0_limit=None__kg.json'
```

If missing, build exactly as the original notebook (no API calls):

```bash
python -u kbs_original_byokg_3shot_fincausal_openrouter.py \
  --build-original-kg --sample 20
```

This step may construct the original gold-derived KG, which can overlap evaluation documents.

## 3. Verify source, KG, prompts and evaluation population (free)

```bash
python -u kbs_original_byokg_3shot_fincausal_openrouter.py \
  --sample 20 --workers 12 --batch 48
```

Expected checks:

- `ORIGINAL SOURCE: VERIFIED archive`
- `DATASET fincausal: all_rows=967 ... evaluation_filter=all`
- `HISTORICAL KG CONTENT: PASS` with actual train.csv documents/nodes/edges
- `3-shot prompt parity: PASS`
- `DRY RUN PASS. No OpenRouter requests.`

**Check the actual KG-source overlap count.** If many evaluation documents contributed gold relations directly to the KG, the resulting micro-F1 cannot be treated as independent generalization performance.

## 4. Paid 20-document pilot

```bash
source ~/.config/ragtree/openrouter.env
python -u kbs_original_byokg_3shot_fincausal_openrouter.py \
  --sample 20 --workers 12 --batch 48 --execute
```

## 5. Extend to the full historical 967-document population

```bash
python -u kbs_original_byokg_3shot_fincausal_openrouter.py \
  --sample all --workers 12 --batch 48 --execute
```

The script reuses the 20 saved predictions and immediately prints micro-F1 after completion. Output is isolated under:

```text
results/kbs_provider_ab/original_byokg_three_shots/fincausal/preferred_original_all_967/
```

Read the final report:

```bash
cat results/kbs_provider_ab/original_byokg_three_shots/fincausal/preferred_original_all_967/comparison.json
```

## 6. Free offline rescoring

```bash
python -u kbs_original_byokg_3shot_fincausal_openrouter.py \
  --sample 20 --rescore-only
```

`--rescore-only` refuses to run if any requested record is missing, never calls an API, and may rewrite only derived comparison and predictions files, not raw cached responses.

## Important scientific caveats

1. Original KG uses gold relations of all `train.csv` rows. The report prints exactly how many scored documents are KG sources. It computes F1 excluding these and the demonstration documents **only when that leaves at least one record**; otherwise F1 is `null` (printed `N/A`). Even the remaining records may share entity identifiers with graph training data.
2. The original prompt uses a per-document relation-label schema derived from the gold `relations` keys. This is retained for source parity and flagged.
3. The three examples are an explicit extension of the original notebook (which passes no demonstrations). Original vLLM and OpenRouter serving defaults may differ.
4. The first 20 records are a smoke test, not a random or leakage-controlled evaluation subset.
5. There are **no generation kwargs** (`max_tokens`, `temperature`, `reasoning_effort`) unless explicitly specified. This matches the original runner's forwarding behavior.

## Validation before release

- Python syntax compilation and ZIP integrity.
- Verified original SHA-256 archive and original `kg.ipynb` KG/eval commands.
- Original KG builder, retriever, parser and evaluator tested with synthetic FinCausal records.
- Mocked 20 → 30: 10 additional calls, restart at 30: 0 additional calls.
- Mocked 967/967 end-to-end original evaluator and gold-KG-overlap accounting.
- **No OpenRouter API calls were made during tests; synthetic F1 scores are not real results.**
