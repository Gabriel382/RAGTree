# (*) BYOKG-RAG, EventStoryLine — original source, 3-shot OpenRouter, corrected population

## Critical correction to the previous ZIP

The original `tests/processing/kg.ipynb` from `RAGTree-xquality.zip` contains:

```bash
python scripts/build_kg_from_preprocessed.py \
  --dataset-key eventstoryline \
  --doc-types full \
  --limit 10

python scripts/run_kg_rag_relations.py \
  --dataset-key eventstoryline \
  --backend vllm \
  --doc-type-filter full \
  --kg-path data/kg/eventstoryline__types=full_skip=0_limit=10__kg.json
```

The original builder selects the **first ten `full` records AFTER type filtering**, extracts their **gold-labelled relations**, and writes a `LocalGraphStore`. The original runner scores **`full` records only**. In your dataset, **443 total records consist of 254 `full` and 189 other types**. The prior package erroneously asserted there were 443 `full` records and stopped before KG validation, prompts or API calls. That was our runner error, not a problem with your dataset.

### Which KG does the corrected runner use?

Your file `data/kg/eventstoryline__types=full_skip=0_limit=10__kg.json` **already exists**. The runner **reads that file and does not rebuild or overwrite it**. It independently reconstructs the exact expected in-memory graph using the archived `_iter_docs`, `_extract_triples_from_doc` and original `LocalGraphStore`, then verifies:

- Metadata: dataset=`eventstoryline`, `doc_types=full`, `skip=0`, `limit=10`.
- Exactly ten build documents; every stored graph node and node attribute.
- Every relation edge with its `source=gold`/`document_id` metadata.
- Adjacency and graph statistics.

A mismatch stops the run **before** paid API calls. If you deliberately want to rebuild a missing KG, use the separate `--build-original-kg` command, which never overwrites an existing KG. Because the graph includes gold relations from ten of the evaluation documents, this introduces label leakage. The per-document gold-derived schema and demonstration overlap are also reported.

### Reinstall from Windows PowerShell

```powershell
scp -i "$HOME\.ssh\id_ed25519_server2" `
  "$HOME\Downloads\KBS_BYOKG_Original_3shot_EventStoryLine_POPULATION_FIXED.zip" `
  galencarmedeiro@192.168.20.15:~/git/postdoc/ragtree/
```

Then on Linux:

```bash
cd ~/git/postdoc/ragtree
python -m zipfile -e KBS_BYOKG_Original_3shot_EventStoryLine_POPULATION_FIXED.zip .
```

This overwrites only the previous standalone runner and re-extracts its source-verified isolated archive. **It does not modify your installed RAGTree files or your KG.**

### Free preflight — original notebook population (254)

```bash
python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --sample 20 --workers 12 --batch 48
```

Expected:

```
DATASET eventstoryline: all_rows=443 full_rows=254 evaluation_filter=full
HISTORICAL KG CONTENT: PASS; exact original builder result matched
3-shot prompt parity: PASS
CHECKPOINT cached=0 pending=20 sample=20
DRY RUN PASS. No OpenRouter requests.
```

### Paid 20-doc pilot, then historical filtered population

```bash
source ~/.config/ragtree/openrouter.env
python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --sample 20 --workers 12 --batch 48 --execute

python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --sample all --workers 12 --batch 48 --execute
```

`--sample all` evaluates **254/254 `full` documents**, according to the archived notebook, and the second command reuses checkpoints from the first. Output root:

```
results/kbs_provider_ab/original_byokg_three_shots/eventstoryline/preferred_original_full_254/
```

### Optional: 443-document extension (NOT historical notebook protocol)

To evaluate the entire EventStoryLine dataset with the same KG and three demonstrations:

```bash
python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --doc-type-filter all --sample 20 --workers 12 --batch 48
```

Remove the dry-run by adding `--execute`, then increase `--sample` to `all` to evaluate 443 documents. It uses a **separate checkpoint root**:

```
results/kbs_provider_ab/original_byokg_three_shots/eventstoryline/preferred_original_all_443_extension/
```

Full results under a 254-record `full` evaluation and 443-record `all` evaluation **must not be conflated**. The submitted manuscript's aggregate 443-document count and historical BYOKG score (11.89%) require checking against the historical evaluation JSON before claiming a direct denominator match. Further, adding three demonstrations and changing vLLM to OpenRouter makes this a new protocol, not an exact numerical replication.

### Validation of this replacement (mocked inference, zero paid calls)

- Python syntax compiled and the SHA-verified original archive loaded.
- Original archived builder created a KG from 10 `full` records in a 443-row synthetic dataset with 254 `full` records.
- Complete graph content matched: nodes, attributes, edges, edge metadata, adjacency and statistics.
- `full`: 20 records, extension to 30 made exactly 10 new calls, re-running 30 made **0** new calls, `--rescore-only` made 0 calls, complete `254/254` scored by original evaluator.
- `all` extension: `443/443` scored by original evaluator, separate checkpoints.
- Synthetic F1 values are NOT real EventStoryLine benchmark results.
