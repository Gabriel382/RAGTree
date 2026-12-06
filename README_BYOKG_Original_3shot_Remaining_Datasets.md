# (*) BYOKG-RAG: DocRED, CausalBank and MAVEN-ERE

This is the **single** five-step runner for the three BYOKG-RAG datasets remaining after EventStoryLine and FinCausal. It restores the **archived original** KG-RAG strategy, original local graph store/retriever, archived LLM prompt construction and relation postprocessor, and original micro-F1 evaluator. It adds **exactly three labeled examples** to the inference messages, 12 parallel OpenRouter workers, resume-safe per-document checkpoints, and one report **immediately after each dataset**. It does not overwrite installed RAGTree source files or an existing KG.

The original BYOKG-RAG notebook did **not** include demonstrations. These are three-shot **extensions**, not byte-identical reproduction of the original vLLM calls. The per-document allowed relation names are also derived from gold annotations, as in the original code, so the benchmark is not strictly leakage-free.

## Confirmed original notebook configuration

| Dataset | Original KG construction | Original scored population | Three-shot pool (matching previous OntoRAG tests) |
|---|---|---|---|
| `docred_causal` | `--doc-types train_annotated --skip 0` (all rows) | `--doc-type-filter dev` (998) | `dev` |
| `causalbank` | `--doc-types resulted_from --skip 0` (all rows) | `--doc-type-filter all` (1080) | `resulted_from` |
| `maven_ere` | `--doc-types train --skip 0` (all rows) | `--doc-type-filter all` (3516) | `train` |

The following were read from `tests/processing/kg.ipynb` and the original `scripts/run_kg_rag_relations.py`, rather than guessed. All three use the original KG retriever with `max_hops=1`, `max_triples=200`; no generation kwargs are sent by default. The three examples use the deterministic OntoRAG row-level greedy relation-coverage selection, and are passed as three original-formatted user documents and three gold JSON assistant responses preceding the target user message. DocRED demos are chosen from `dev` even though its KG was built from `train_annotated`. Any overlapping demonstrations are reported.

## Package contents

- `kbs_original_byokg_3shot_remaining_openrouter.py` — single campaign runner.
- `kbs_byokg_original/` — pristine SHA-256-manifest-verified copy of **138 original files**, including `tests/processing/kg.ipynb`, original KG builder, retriever, graph store, strategy, prompt/config, parser and evaluator.
- `README_BYOKG_Original_3shot_Remaining_Datasets.md` — this document.

## 1. Transfer from Windows, unpack on Linux

In Windows PowerShell:

```powershell
scp -i "$HOME\.ssh\id_ed25519_server2" `
  "$HOME\Downloads\KBS_BYOKG_Original_3shot_Remaining_Datasets_VERIFIED.zip" `
  galencarmedeiro@192.168.20.15:~/git/postdoc/ragtree/
```

On the server:

```bash
cd ~/git/postdoc/ragtree
python -m zipfile -e KBS_BYOKG_Original_3shot_Remaining_Datasets_VERIFIED.zip .
```

## 2. Verify or build the historical KGs (free, no paid API requests)

First, run the normal free preflight. It *verifies* the complete content of any existing KG against an in-memory rebuild using the archived original source. It does **not** replace KGs.

```bash
python -u kbs_original_byokg_3shot_remaining_openrouter.py \
  --datasets all --sample 20 --workers 12 --batch 48
```

If a specific KG is missing, the runner refuses to infer. To build **only missing** KGs exactly as in the archived notebook, run this explicitly, then rerun the preflight above:

```bash
python -u kbs_original_byokg_3shot_remaining_openrouter.py \
  --datasets all --build-original-kg --sample 20
```

**Warning:** These KGs contain gold relations from the named input split. In particular, the `train`/`resulted_from` documents may also be part of the evaluation population. The runner flags all KG-source/evaluation overlap. If there are zero independent documents, it prints `N/A` instead of a fictitious leakage-excluded F1.

## 3. Paid pilot: first 20 documents of each dataset

```bash
source ~/.config/ragtree/openrouter.env
python -u kbs_original_byokg_3shot_remaining_openrouter.py \
  --datasets all --sample 20 --workers 12 --batch 48 --execute
```

First DocRED (20/998 `dev`), then CausalBank (20/1080), then MAVEN-ERE (20/3516). F1 is printed and checkpointed **after each dataset**, before the next starts. A one-document paid precheck precedes each parallel wave. Any exception stops further processing, retaining all saved predictions.

## 4. Extend to the complete original notebook populations

```bash
python -u kbs_original_byokg_3shot_remaining_openrouter.py \
  --datasets all --sample all --workers 12 --batch 48 --execute
```

All 20 existing predictions from each pilot are reused automatically, if their exact source, graph, model, route and three-example fingerprint match. The complete campaign contains **5,594 document evaluations** across the three datasets.

To run just one dataset, use one of:

```bash
python -u kbs_original_byokg_3shot_remaining_openrouter.py --datasets docred_causal --sample all --workers 12 --batch 48 --execute
python -u kbs_original_byokg_3shot_remaining_openrouter.py --datasets causalbank --sample all --workers 12 --batch 48 --execute
python -u kbs_original_byokg_3shot_remaining_openrouter.py --datasets maven_ere --sample all --workers 12 --batch 48 --execute
```

## 5. Outputs and offline scoring

Each completed experiment immediately prints precision/recall counts, micro-F1, and separately the subset F1 **excluding KG-source and demonstration documents** when any are available. No extra API request is necessary for the subset diagnostic. The three original notebook populations are retained.

```text
results/kbs_provider_ab/original_byokg_three_shots/docred_causal/preferred_original_dev_998/comparison.json
results/kbs_provider_ab/original_byokg_three_shots/causalbank/preferred_original_all_1080/comparison.json
results/kbs_provider_ab/original_byokg_three_shots/maven_ere/preferred_original_all_3516/comparison.json
results/kbs_provider_ab/original_byokg_three_shots/summary_all_completed.json
```

For a **strictly offline** rescore of an already complete population:

```bash
python -u kbs_original_byokg_3shot_remaining_openrouter.py \
  --datasets all --sample all --rescore-only
```

`--rescore-only` never sends an API request and refuses to proceed for any dataset missing checkpoint records. It may regenerate derived comparison JSON/JSONL but does not modify raw prediction records.

## Validation performed

- Cross-checked all 138 bundled files **individually** against the original `RAGTree-xquality.zip` archive, with no differences.
- Full original KG reconstruction, SHA verification, prompt builder, retriever and evaluator exercised on synthetic data for all three datasets.
- Resume on `20 → 30`: only the missing ten calls per dataset; restarting at 30: zero additional calls.
- Full mock execution of **998 + 1080 + 3516 documents**; restarting the full set: zero additional calls.
- Positive relation-pair parser test with the original evaluator for all three datasets.
- Missing KG across the `all` campaign: blocked **before** API requests; `--rescore-only` with a missing record also blocked.
- **No real OpenRouter inference has been run for the three new datasets in this package's tests.** All test scores are synthetic and are not experimental results.

## Methodological limits

- The KG is sourced from **gold relations**, and may include evaluated documents, just as the original notebook did.
- The allowed relation labels are taken from each evaluated document's **gold `relations` keys**, preserving the original algorithm but conveying label-space information.
- Three-shot prompts differ deliberately from the notebook's no-shot prompts; OpenRouter serving and original vLLM may also differ.
- A zero/low DocRED result may reflect relation-code formatting and schema filtering. This runner **does not silently add an alias-fixing normalizer**, since that would modify original BYOKG-RAG postprocessing. Retain raw responses and audit before considering a separately scored correction.
