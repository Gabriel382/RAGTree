# (*) BYOKG-RAG — archived original + 3 demonstrations, EventStoryLine

This is a **three-shot extension of the original BYOKG-RAG implementation**, not a claim of exact historical response reproduction. It uses the original code from `RAGTree-xquality.zip` and the same changes as the other revised methods: OpenRouter `openai/gpt-oss-20b`, 12 parallel workers, batches of 48, per-document atomic checkpoints, safe resumption, an unpaid preflight and F1 printed at completion. The model's 3 examples are supplied as separate user/assistant demonstration turns immediately before the target original user message.

## Historical basis and method identity

From the submitted KBS manuscript, KG-based RAG Table 9:

| Dataset | BYOKG-RAG | CommunityRAG | Triple KG-RAG |
|---|---:|---:|---:|
| MAVEN-ERE | **78.87%** | 6.38% | 5.53% |
| EventStoryLine | **11.89%** | 7.99% | 5.14% |
| FinCausal | 97.66% | 97.98% | 97.88% |
| DocRED | **16.41%** | 0.81% | 15.69% |
| CausalBank | **2.22%** | 0.87% | 0.64% |

BYOKG-RAG is the historical KG-family winner across the event-centered datasets and broadly across the five datasets. The chosen smallest dataset is **EventStoryLine, 443 full-type documents**.

The original source `tests/processing/kg.ipynb` specifies:

```text
python scripts/build_kg_from_preprocessed.py \
  --dataset-key eventstoryline --doc-types full --limit 10

python scripts/run_kg_rag_relations.py \
  --dataset-key eventstoryline --backend vllm \
  --doc-type-filter full \
  --kg-path data/kg/eventstoryline__types=full_skip=0_limit=10__kg.json
```

The runner uses the exact `KGRagRelationStrategy`, `KGRetriever` and `LocalGraphStore` from the source archive, with original retrieval at **1 hop and at most 200 triples**. It retains the original original system prompt, KG context in JSON and triples, relation inference, JSON extraction, relation normalizer and official evaluator. No changes are made to installed files. The entire `ragtree/` package in the ZIP is imported in isolation, after checking per-file SHA-256 manifest, to avoid source drift previously encountered on the server.

The original `run_kg_rag_relations.py` did not accept shots, so the three demonstrations are an **intentional, documented experimental extension**. The original target prompt is unchanged; each example is created using the original builder with its own KG fragment and gold JSON answer. The OpenRouter generation kwargs are omitted by default, as in the original `.chat(messages)` adapter; `--max-tokens`, `--temperature`, and `--reasoning-effort` are optional protocol changes and should not be supplied for the reference run.

## Copy to Linux

Extract nothing on Windows. From **Windows PowerShell**, copy the single ZIP:

```powershell
scp -i "$HOME\.ssh\id_ed25519_server2" `
  "$HOME\Downloads\KBS_BYOKG_Original_3shot_EventStoryLine_VERIFIED.zip" `
  galencarmedeiro@192.168.20.15:~/git/postdoc/ragtree/
```

From **Linux** (with `postdocvenv` activated):

```bash
cd ~/git/postdoc/ragtree
python -m zipfile -e KBS_BYOKG_Original_3shot_EventStoryLine_VERIFIED.zip .
```

## Prepare the historical local KG, if absent (free)

First, see whether the exact historical file exists:

```bash
ls -lh data/kg/eventstoryline__types=full_skip=0_limit=10__kg.json
```

If missing, the runner can build it using the archived original builder's document selection, triple extractor and `LocalGraphStore`. **This explicitly uses 10 GOLD-labelled evaluation documents**:

```bash
python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --build-original-kg --sample 20
```

It **does not** overwrite an existing graph and **never** contacts OpenRouter. If an existing graph has incompatible metadata, the runner stops rather than silently rebuilding it.

## Free source and data preflight

```bash
python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --sample 20 --workers 12 --batch 48
```

Look for `ORIGINAL SOURCE: VERIFIED`, `DATASET ... full_rows=443`, `Examples: 3`, `HISTORICAL KG PROVENANCE: PASS`, `3-shot prompt parity: PASS` and `DRY RUN PASS`. The historical KG check compares every stored edge with the original first-10-document gold relation edges, preventing stale graph files from silently altering the test.

## Paid 20-document test

```bash
source ~/.config/ragtree/openrouter.env
python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --sample 20 --workers 12 --batch 48 --execute
```

One single-document request is made first and saved. If it has an empty answer or a truncated finish, the runner stops before sending the parallel wave. Each successful wave saves an atomic JSON file per evaluated row. Request failures stop the wave and leave saved records recoverable.

A successful run prints `FINISHED ... MICRO-F1 = ...%`, with independent TP/FP/FN, plus the F1 excluding documents appearing in the three demonstrations and the **ten KG construction documents**.

## Extend safely to all 443

```bash
python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --sample all --workers 12 --batch 48 --execute
```

All existing valid records are reused; with `--sample 20` already completed, exactly 423 remaining records should be pending (unless records have previously been added). It prints final micro-F1 immediately.

## Strictly offline rescore, with no API key

```bash
python -u kbs_original_byokg_3shot_eventstoryline_openrouter.py \
  --sample 20 --rescore-only
```

`--rescore-only` refuses to proceed if any selected record is missing. Original report and checkpoint folder:

```text
results/kbs_provider_ab/original_byokg_three_shots/eventstoryline/preferred_original/comparison.json
results/kbs_provider_ab/original_byokg_three_shots/eventstoryline/preferred_original/predictions.jsonl
results/kbs_provider_ab/original_byokg_three_shots/eventstoryline/preferred_original/records/
```

## Validity disclosures required in the journal

1. **Gold-derived KG**. The original notebook explicitly constructs this KG from the first 10 `full` records, using their gold relation triples. If they are also evaluated, this is direct gold information in the retrieval context.
2. **Gold-derived label schema**. The archived strategy infers each document's allowed relation labels from `doc['relations'].keys()`. This exposes information derived from gold labels even outside the 10 KG construction documents.
3. **Few-shot overlap**. Three labeled examples may occur in the evaluated dataset. Both the full and demonstration/KG-excluded F1 are reported. Note: removing the source documents does **not** prove that the remaining evaluation is leakage-free, because other documents may share graph entities or relation schemas.
4. **Three-shot extension**. The original BYOKG notebook did not use 3 shots. The new score is therefore not a literal reproduction of its historical 11.89% EventStoryLine F1.
5. **Model/provider defaults**. OpenRouter may serve different inference settings than the historical local vLLM server. No generation kwargs are forwarded by default, matching the original client signature but not guaranteeing identical backend defaults.

## Validation performed before release

- ZIP code origin checked against repository ZIP with full SHA256 manifest.
- `python -m py_compile` passed.
- Original KG builder executed on synthetic 443 documents; created 10-document historical KG with original `LocalGraphStore` and original relation extraction.
- Real archived strategy retrieval, prompt builder, JSON parser, normalizer and official evaluator exercised under mocked OpenRouter transport; no paid requests.
- 20-document run completed, extended to 30 with **10 new calls**, restarted 30 with **0 new calls**; offline `--rescore-only` made **0 calls**.
- The archived evaluator's TP/FP/FN matched an independent aggregate calculation.
- No synthetic F1 is a real EventStoryLine result. Real results require the user's server run.
