# (*) Original CommunityRAG + Triple KG-RAG, all five datasets

Unified 3-shot OpenRouter experiment using the **unmodified original implementations** from the uploaded `RAGTree-xquality.zip` snapshot. This is the remaining pair of KG-RAG methods after BYOKG-RAG. All original sources (141 `.py`/`.yaml`/`.ipynb` files) are frozen in `kbs_kgrag_original/` and checked using their SHA-256 manifest before execution. No installed RAGTree files or existing knowledge graphs are rewritten.

**Methods:** `community` (CommunityRAG / `community_kgrag`) and `triple` (Triple KG-RAG / `triple_kg_rag`).

**Modifications:** three actual labeled demonstration rows per request, OpenRouter `openai/gpt-oss-20b`, 12 parallel network workers (batch 48), single-document precheck, individual atomic JSON checkpoints, exact protocol identities, per-method F1 immediately upon completion, and per-dataset summaries. No generation kwargs are forwarded by default, matching the original calling pattern.

**Scientific scope:** These runs are **three-shot extensions**, not exact vLLM/no-shot reproduction. Both methods call their ORIGINAL `_few_shot_block` and ORIGINAL `_build_messages`. They do not use BYOKG's multi-message prompting. Original per-document relation label keys are derived from gold annotations, and original gold-relation KG artifacts may include scored documents. Both effects are documented; scores outside KG-source and demo documents are reported separately where available.

## Original notebook settings

Read directly from `tests/processing/kg.ipynb` and the original `scripts/run_community_kgrag_relations.py` / `scripts/run_triple_kg_rag_relations.py`.

| Evaluation order | Dataset | Scored docs | Historical KG source | Community historical F1 | Triple historical F1 |
|---|---|---:|---|---:|---:|
| 1 | EventStoryLine | 443 (`all`) | first 10 `full` docs | 7.99% | 5.14% |
| 2 | FinCausal | 967 (`all`) | all `train.csv` docs | 97.98% | 97.88% |
| 3 | DocRED | 998 (`dev`) | all `train_annotated` docs | 0.81% | 15.69% |
| 4 | CausalBank | 1080 (`all`) | all `resulted_from` docs | 0.87% | 0.64% |
| 5 | MAVEN-ERE | 3516 (`all`) | all `train` docs | 6.38% | 5.53% |

**Original CommunityRAG:** `data/kg_community/<dataset>/` from `scripts/build_community_kgrag_index.py` against the specific historical KG file, `BAAI/bge-m3`, `top_communities=3`, `top_sentences=3`, `max_ctx_chars=3000`, original two-stage community/sentence retrieval, original prompt schema pruning, original parsing and normalization. The archived notebook sometimes requested three examples using `shot-type=all` (which collected zero). We explicitly choose three positive examples, as requested in (*).

**Original Triple KG-RAG:** original `TripleKGRetriever`, `max_hops=1`, `max_triples=120`, `include_in_edges=True`, `max_triples_in_text=80` (launcher default, not overridden in notebook), original formatting and parser. The original launcher auto-selects the KG by file modification time unless given a KG path. Our runner **pins the historical KG path** so later-created graph files cannot change the experiment unexpectedly.

**Demonstrations:** same row-level greedy label-coverage policy used in the prior OntoRAG and BYOKG (*) runs, favoring `train.csv` (FinCausal), `dev` (DocRED), `resulted_from` (CausalBank), `train` (MAVEN-ERE), and labeled records across the EventStoryLine corpus. FinCausal may yield three rows drawn from only two distinct document IDs. Document/demonstration overlap is tracked.

## 1. Upload and extract on server

Windows PowerShell (after downloading the ZIP into Downloads):

```powershell
scp -i "$HOME\.ssh\id_ed25519_server2" `
  "$HOME\Downloads\KBS_CommunityRAG_Triple_KGRAG_Original_3shot_VERIFIED.zip" `
  galencarmedeiro@192.168.20.15:~/git/postdoc/ragtree/
```

On Linux:

```bash
cd ~/git/postdoc/ragtree
python -m zipfile -e KBS_CommunityRAG_Triple_KGRAG_Original_3shot_VERIFIED.zip .
```

This creates `kbs_original_kg_remaining_3shot_openrouter.py` plus `kbs_kgrag_original/` and README. It does not modify existing `ragtree/` or `configs/`.

## 2. Source and artifact preflight (zero paid LLM calls)

```bash
python -u kbs_original_kg_remaining_3shot_openrouter.py \
  --methods both --datasets all --sample 20 --workers 12 --batch 48
```

All five historical KGs are compared **in memory** against the exact archived original `build_kg_from_preprocessed.py` builder, including full graph content, graph metadata and source splits. The separate CommunityRAG indexes must also exist, with source KG paths and graph edge counts matching the original KGs, and all required FAISS and embedding files present. Checkpoints include index SHA-256 fingerprints.

**Index provenance qualification:** the original CommunityRAG `meta.json` does **not** record the KG input content hash. Even if it points to the correct path, it cannot mathematically establish that a pre-existing index was built from identical KG bytes. If this matters for a leakage-free comparison, rebuild indexes in a separate clean experiment.

If a CommunityRAG index is absent, use the archived original builder (no paid OpenRouter calls):

```bash
python -u kbs_original_kg_remaining_3shot_openrouter.py \
  --methods community --datasets all --build-community-indexes
```

If one index directory exists but is incomplete, this refuses to overwrite it. Inspect that directory manually before moving or deleting anything. Existing indexes are never automatically replaced. This original builder needs `faiss`, `python-louvain`, `networkx`, `numpy`, `sentence-transformers`, and access to the `BAAI/bge-m3` model. Build uses `--device cpu` and the notebook's default builder flags. If your environment lacks the dependencies, install them into `postdocvenv` before building:

```bash
python -m pip install faiss-cpu python-louvain sentence-transformers
```

When only Triple KG-RAG is needed or the community indexes are not yet built, it can run independently:

```bash
python -u kbs_original_kg_remaining_3shot_openrouter.py \
  --methods triple --datasets all --sample 20
```

## 3. 20-document paid pilot for all 10 combinations

```bash
source ~/.config/ragtree/openrouter.env
python -u kbs_original_kg_remaining_3shot_openrouter.py \
  --methods both --datasets all --sample 20 \
  --workers 12 --batch 48 --execute
```

This runs 20 documents *per method per dataset* (200 inference tasks in total), always smallest to largest. For each dataset, CommunityRAG is scored first and **prints F1 immediately**, then Triple KG-RAG prints F1, then the dataset summary is printed. Every request and retrieval trace is saved. CommunityRAG's original CPU SentenceTransformer/FAISS retrieval is serialized for thread safety; OpenRouter requests remain concurrent across the 12 workers.

## 4. Extend to complete 14,008-task campaign

```bash
python -u kbs_original_kg_remaining_3shot_openrouter.py \
  --methods both --datasets all --sample all \
  --workers 12 --batch 48 --execute
```

The 200 pilot predictions are reused **only if the entire source/config/KG/index/shot/generation/route fingerprint matches**. All 14,008 method-document evaluations cover five datasets (7,004 documents for each of two methods). After pilot reuse, 13,808 remain.

You can also run only one method or one dataset, for example:

```bash
python -u kbs_original_kg_remaining_3shot_openrouter.py \
  --methods community --datasets eventstoryline --sample all \
  --workers 12 --batch 48 --execute
```

## 5. Reports and offline rescore

Each combination reports its original micro precision/recall/F1 and TP/FP/FN, an additional F1 excluding KG gold-source and demonstration document IDs, retrieval evidence and observed API usage. If no independent documents remain, the excluded score is **N/A**, not zero.

```text
results/kbs_provider_ab/original_remaining_kgrag_three_shots/eventstoryline/community/preferred_original_generation/comparison.json
results/kbs_provider_ab/original_remaining_kgrag_three_shots/eventstoryline/triple/preferred_original_generation/comparison.json
...
results/kbs_provider_ab/original_remaining_kgrag_three_shots/summary_all_completed.json
```

An already complete run can be rescored without sending any API requests:

```bash
python -u kbs_original_kg_remaining_3shot_openrouter.py \
  --methods both --datasets all --sample all --rescore-only
```

If any checkpoint is missing, rescore-only **fails without inference**.

## Validation performed before release

- 141 bundled archived source files fingerprinted against the user-supplied `RAGTree-xquality.zip`; no changes to the method algorithms.
- Synthetic end-to-end tests of **all 10 dataset/method combinations** using archived original prompt builders, retrievers/strategy parsers and official evaluator.
- 20 → 30 (DocRED 20 → 25) mocked requests: only missing records inferred; rerunning fully cached run: **zero new requests**.
- The archived original CommunityRAG index builder exercised on a synthetic gold-KG with lightweight stub embedding/FAISS dependencies, confirming creation of its graph/community/index metadata and artifacts.
- Real Hugging Face BGE-M3 embedding inference and real OpenRouter calls were **not** performed during this local test; actual scores are to be measured on your server.

### Scientific limitations

The KG sources contain gold relations and sometimes overlap the documents being scored (especially MAVEN-ERE). Exact document-specific gold relation schemas are still supplied by the original runner. Three-shot examples may overlap scored documents. These results should be presented as **historical-code three-shot OpenRouter adaptations** with explicit leakage diagnostics, not an independent held-out method ranking. A controlled no-KG/no-overlap ablation is still needed to establish retrieval benefit.
