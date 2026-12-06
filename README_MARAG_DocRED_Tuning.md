# MARAG DocRED: controlled parameter search

Run from the RAGTree checkout with its existing virtual environment. The original 143 source files (including the agentic notebook and MARAG launcher) are checked against the source manifest. The runner isolates those files, leaving the installed repository and artifacts untouched. The notebook uses `dev`, `docredontology`, the original linked-doc JSONL, the original train_annotated corpus KG, Wikipedia and Wikidata enabled, 3 examples from dev, `max_llm_calls=10`, `kg_max_triples=40`, temperature 0, max_tokens 1024. The actual archived graph has at most three LLM calls, so increasing max_llm_calls beyond 3 is ineffective.

## Commands

    python -m zipfile -e KBS_MARAG_DocRED_Tuning.zip .
    python -u kbs_marag_docred_tune.py --stage tune --sample 20 --workers 12 --batch 48
    source ~/.config/ragtree/openrouter.env
    python -u kbs_marag_docred_tune.py --stage tune --sample 20 --workers 12 --batch 48 --execute
    python -u kbs_marag_docred_tune.py --stage tune --sample all --workers 12 --batch 48 --execute
    python -u kbs_marag_docred_tune.py --stage holdout --sample all --workers 12 --batch 48 --execute

The first command after extraction is dry-run preflight; no paid calls or web requests. `langgraph`, `requests`, `rdflib`, `PyYAML` and existing repo dependencies must be installed. The original KG loader is used exactly; it can return a map with a `graph` key instead of document IDs when given a corpus graph. The preflight prints usable per-document KG coverage and ontology-link coverage. No new KG is constructed or gold relations injected. External context snapshots are frozen per document during the paid campaign, including any original web-tool failures. The archived strategy's original base prompt, gap critic, verifier, merge, and endpoint normalizer are used. The provider is OpenRouter GPT-OSS-20B with the previous preferred provider order, fallback enabled, temperature 0, and explicit output token budgets. A retry loop handles transient HTTP failures and incomplete reads. Actual API responses and exact requests are preserved under `calls`; completed variant-document records under `variants`. Identical requests on the same document are reused across variants, and the output directory locks source, inputs and split. Run only one campaign process at a time.

## Eight configurations

* original_1024: historical budget, both agents, strict labels, original tools.
* tokens4096_strict: 4096 budget, both agents, strict labels.
* tokens4096_alias: 4096 budget, both agents, unambiguous P-code aliases normalized before merge and verification.
* tokens4096_alias_noverify: gap critic on, verifier off.
* tokens4096_alias_nogap: gap critic off, verifier on.
* tokens8192_alias: 8192 budget, both agents.
* tokens8192_alias_noverify: 8192 budget, verifier off.
* tokens4096_alias_noweb: 4096 budget, both agents, Wikipedia and Wikidata omitted from prompts.

All retain three actual labeled historical dev demonstration rows. Alias normalization is a declared implementation change, not pure hyperparameter tuning: only exact unambiguous P-code -> allowed label mappings, with no JSON repair or endpoint inventions. The historical allowed relation schema is retained, so scores are not leakage-free. The 80 validation documents and 915 remaining documents are deterministically selected by hashed document IDs, excluding the 3 demonstration documents. The first 20 are a prefix of the 80. Pilot scores do not select the winner; the full 80 do. Winner is selected by micro-F1, ties by fewer LLM calls, then variant name, and locked. The 915-document set is held out from this search, not a pristine new test set. Compare competing methods on the same IDs, not full-dataset F1 alone. If needed after held-out evaluation, `--stage full --sample all --execute` reports all 998 dev documents with the locked winner, reusing records; this is descriptive, includes tuning and demonstration documents, and is not a held-out result. Do not select another configuration using holdout scores. If new designs are considered, use a separate development split and fresh held-out population.

## Validation and limitations

Python compilation and synthetic end-to-end execution passed: original archived node callbacks, actual original evaluator, 2-document pilot/resumption, all eight variants on 80 synthetic documents, winner locking and 915-document holdout preflight. Local test substituted a simple linear LangGraph shim and mocked OpenRouter and external HTTP; no real API calls or real DocRED data were available locally. Real-server dry run and pilot are essential. The runner cannot guarantee a target F1. Historical 28.25% MARAG and the previously observed OG-RAG 44.49% alias-normalized score are full-population descriptive references. Report the alias-normalized variant separately from strict historical reproduction.
