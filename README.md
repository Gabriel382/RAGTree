# KBS — one-time index construction audit

The historical preflight logs of 24 November 2026 report the source KG and community sizes in `community_encoding_scenarios.csv`. No original elapsed build times were recovered. The CSV's three throughput scenarios (10, 50, 100 nodes/s) are explicitly hypothetical sensitivity calculations, **not estimates calibrated to the server** and not end-to-end build times. Do not insert them into the article as empirical measurements.

## Run on litis-llm in the existing RAGTree environment

```bash
cd ~/git/postdoc/ragtree
# Activate the existing postdocvenv as usual.
python kbs_index_timing.py --repo . --output results/kbs_index_inventory_20261205
python -u kbs_index_timing.py --repo . --output results/kbs_index_build_20261205 --execute
```

The first command inventories the existing graph, TTL, and persisted indexes, including checksums, FAISS vector counts (when available), community embedding array sizes and metadata. The second runs the archived builders, in fresh output directories, using cached local models and the recorded settings. It does not rerun relation extraction or call OpenRouter. The default archive is `kbs_kgrag_original` from the historical Community/Triple package. If the original archived scripts are located elsewhere, specify `--archive /path/to/verified/archive`. Missing scripts or files are logged as failures, not zero-duration builds. No installed source or production index is overwritten. Ensure sufficient disk space for separate rebuilt artifacts.

To measure a smaller dataset first:

```bash
python -u kbs_index_timing.py --repo . --datasets eventstoryline --output results/kbs_index_pilot_20261205 --execute
```

To measure one stage, use `--stages kg`, `--stages chunk` or `--stages community`. To repeat use `--repeats 3`; each repeat uses a fresh directory, but the OS/model cache may be warm. The KG worker uses the archived builder's original iteration/extraction functions and local graph store, times graph construction and serialization (excludes comparison against the archived graph), and verifies equality to the historical artifact. Chunk and community stages time the complete builder process (including imports/model loading, local embedding, indexing, serialization). Model download is disabled. The Community builder is checked against historical edge/community counts and disabled sentence FAISS. A mismatch is not counted as a valid rebuild. All builder logs are saved. If the archive's chunk builder is missing, recover the original `scripts/build_chunk_orag_index.py` from the verified original snapshot; do not silently substitute a modified builder.

## Outputs

- `index_inventory.csv`: historical resource counts and fingerprints.
- `environment.json`: environment details.
- `index_build_times.csv`: per-run wall time, process elapsed time, success/failure, builder/input hashes, and output index sizes.
- `index_build_summary.csv`: per-dataset median, range and provenance of successful repeats.
- Individual build logs and artifacts in separate directories.

Report these as **retrospective measured rebuilds**, not historical runtime measurements. KG creation is a shared initial cost for the KG-based methods that use the same artifact. Do not add that cost repeatedly for each method or LLM when the resource is shared. Community index construction is additional to the KG, while Chunk-O-RAG builds its own ontology index. Other initialization/linking costs remain outside these measurements unless independently instrumented. The baseline, ICL and CoT do not require these offline knowledge indexes. Do not report their full preprocessing costs as zero. The test only addresses the three identified offline build stages, not all method-specific in-memory initialization or ontology linking costs.

For manuscript integration, use measured per-dataset seconds, with a footnote identifying hardware, software, shared resources, and what is excluded. No new historical elapsed times are claimed. No real RAGTree rebuild was run in the chat environment; the provided driver was syntax-checked only.
