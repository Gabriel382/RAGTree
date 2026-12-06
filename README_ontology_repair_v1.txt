KBS Gemma ontology repair v1

Extract these four NEW files into the existing RAGTree repository root. Do not overwrite or delete any historical files/checkpoints. Requires the prior kbs_supp_original archive, kbs_gemma_ograg_local.py, kbs_ontology_retrieval_audit.py, kbs_ontology_repair_preflight.py, and kbs_ontology_relink_pilot.py. Chunk-O-RAG uses its unchanged prior launcher.

1. Full relinking: python -u kbs_ontology_relink_full.py --datasets causalbank,maven_ere --embed-batch 32
   Uses the successful pilot's model digest, original class linking parameters, and a preflight comparing batched and legacy vectors. If batch equivalence fails before checkpoints are written, use --embed-batch 1 for the affected dataset. Do not change protocol mid-run. Re-execute the same command to resume.
2. Pilot: python -u kbs_gemma_ograg_repaired_local.py --datasets all --sample 5 --port 8001 --workers 12 --batch 48 --execute
   python -u kbs_gemma_growlrag_repaired_local.py --datasets causalbank,maven_ere --sample 5 --port 8001 --workers 12 --batch 48 --execute
3. After successful pilots, use --sample all. For three concurrent methods use 8 workers each, including unchanged Chunk-O-RAG.

Separate relink outputs: results/kbs_ontology_repaired_v1/
Separate corrected results: results/kbs_gemma_local_v1/{ograg,growlrag}_3shot_repaired_v1/
Historical results remain untouched. Existing ontology files are unchanged. WordNet-Full lexical classes are generic; EventKG is sparse. Nonempty retrieval does not demonstrate semantic usefulness. Original historical GPT-OSS scores must not be silently compared as if computed with repaired retrieval. Corrected results are a separate experimental condition. Model API transport and embeddings remain local only.

Validation: syntax checks; synthetic native QName retrieval and early-stop equivalence; duplicate-ID alignment; provably empty GrOWL property-scan fast path; mocked batched embedding equivalence; synthetic full relinking/resume and repaired inference/evaluator/checkpoint tests using archived native algorithms. Actual server embeddings and inference still require validation. Batch equivalence is a finite probe, not proof of universal numerical identity.
