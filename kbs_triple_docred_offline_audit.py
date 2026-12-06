#!/usr/bin/env python3
"""Read-only diagnostic of saved Triple KG-RAG DocRED responses. No inference/writes."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
import json

from kbs_original_kg_remaining_3shot_openrouter import (
    ARCHIVE, DATASETS, load_rows, read_json, sha, file_sha, parse_original,
)


def alias_map(raw, allowed):
    """Map short P-codes ONLY when exactly one full allowed label matches.
    Preserve exact keys; never infer labels from gold pair membership.
    """
    buckets = defaultdict(set)
    for key in allowed:
        m = re.fullmatch(r'(P\d+)\s*:\s*.+', key)
        if m: buckets[m.group(1)].add(key)
    mapped, counts = {}, Counter()
    for key, pairs in (raw or {}).items():
        if not isinstance(pairs, list):
            counts['non_list_keys'] += 1
            continue
        if key in allowed:
            dest = key
            counts['exact_keys'] += 1
        elif re.fullmatch(r'P\d+', key) and len(buckets[key]) == 1:
            dest = next(iter(buckets[key]))
            counts['mapped_keys'] += 1
            counts['mapped_pairs'] += len(pairs)
        else:
            counts['ambiguous_keys' if len(buckets.get(key, ())) > 1 else 'unknown_keys'] += 1
            counts['unmapped_pairs'] += len(pairs)
            continue
        mapped.setdefault(dest, []).extend(pairs)
    return mapped, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample', default='20')
    p.add_argument('--output-root', type=Path, default=Path('results/kbs_provider_ab/original_remaining_kgrag_three_shots'))
    a = p.parse_args()
    if a.sample != 'all' and (not a.sample.isdecimal() or int(a.sample) < 1): p.error('sample must be all or a positive integer')
    # Verify the original source and load only the strategy and evaluator classes.
    manifest = read_json(ARCHIVE / 'SHA256_MANIFEST.json')
    for name, digest in manifest['files'].items():
        if file_sha(ARCHIVE / name) != digest: raise RuntimeError('Archived source mismatch: ' + name)
    sys.path.insert(0, str(ARCHIVE))
    import ragtree
    if not Path(ragtree.__file__).resolve().is_relative_to(ARCHIVE.resolve()):
        raise RuntimeError('Original archive not loaded')
    from ragtree.processing.rag.strategies.triple_kg_rag_relations import TripleKGRagRelationStrategy
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator, relations_to_triples
    import yaml
    cfg = yaml.safe_load((ARCHIVE / 'configs/default.yaml').read_text(encoding='utf8'))
    ds = 'docred_causal'
    path = Path(cfg['datasets']['preprocessed'][ds])
    rows = [(rid,d) for rid,d in load_rows(path) if d.get('type') == DATASETS[ds]['eval_type']]
    if len(rows) != DATASETS[ds]['n_eval']: raise RuntimeError('Unexpected evaluation population')
    if a.sample != 'all': rows = rows[:int(a.sample)]
    records = a.output_root / ds / 'triple' / 'preferred_original_generation' / 'records'
    st = TripleKGRagRelationStrategy.__new__(TripleKGRagRelationStrategy)
    original, corrected = (RelationEvalAggregator(ignore_labels={'null'}) for _ in range(2))
    stats = Counter(); examples = []; seen_protocol = set()
    print('READ-ONLY: original Triple KG-RAG DocRED parser + strict P-code alias diagnostic')
    print('No API calls, no graph loading, no checkpoint modifications.')
    print('Original endpoint-normalizer exists:', hasattr(st, '_normalize_pred_endpoints_to_entity_ids'))
    for rid, doc in rows:
        file = records / (rid + '.json')
        if not file.is_file(): raise RuntimeError('Missing checkpoint: ' + str(file))
        rec = read_json(file)
        if rec.get('rid') != rid or rec.get('doc_sha') != sha(doc): raise RuntimeError('Checkpoint/document mismatch: ' + rid)
        seen_protocol.add(rec['protocol_sha'])
        allowed = rec['relation_types']; raw_answer = rec.get('raw_answer') or ''
        raw = st._extract_json_object(raw_answer)
        strict = parse_original(st, doc, allowed, raw_answer)
        saved = rec['pred_relations']
        if strict != saved: raise RuntimeError('Original parser output differs from saved checkpoint: ' + rid)
        mapped, counts = alias_map(raw, allowed)
        stats.update(counts)
        # Apply the EXACT archived parser and its original exception behavior.
        alias_pred = parse_original(st, doc, allowed, json.dumps(mapped, ensure_ascii=False))
        gold = doc['relations']
        original.update(gold_relations=gold, pred_relations=saved)
        corrected.update(gold_relations=gold, pred_relations=alias_pred)
        raw_n = sum(len(v) for v in (raw or {}).values() if isinstance(v,list))
        strict_n = len(relations_to_triples(saved, ignore_labels={'null'}))
        alias_n = len(relations_to_triples(alias_pred, ignore_labels={'null'}))
        stats['parse_failed'] += raw is None
        stats['raw_pairs'] += raw_n
        stats['strict_unique_pairs'] += strict_n
        stats['alias_unique_pairs'] += alias_n
        stats['raw_pairs_but_strict_zero_docs'] += bool(raw_n and not strict_n)
        stats['alias_nonempty_docs'] += bool(alias_n)
        entities = doc.get('entities') or {}
        if isinstance(entities, dict):
            for _, h, t in relations_to_triples(alias_pred, ignore_labels={'null'}):
                stats['alias_pairs_invalid_endpoint'] += h not in entities or t not in entities
        if len(examples) < 5: examples.append((rid,raw_n,strict_n,alias_n,list((raw or {}).keys())[:8],allowed[:6],raw_answer[:180]))
    if len(seen_protocol) != 1: raise RuntimeError('Mixed checkpoint protocol identities')
    for name, agg in [('ORIGINAL STRICT',original), ('ALIAS-ONLY DIAGNOSTIC',corrected)]:
        m=agg.compute_metrics(); c=m['counts']
        print(f'{name}: F1={100*m["micro"]["f1"]:.4f}% TP={c["tp"]} FP={c["fp"]} FN={c["fn"]} docs={c["num_docs_seen"]}')
    print('AUDIT COUNTS:', dict(stats))
    print('Examples: rid, raw pair count, strict unique pairs, alias unique pairs, raw keys, allowed keys (first 6), raw excerpt')
    for ex in examples: print(' ', ex)
    print('AUDIT COMPLETE. No files modified. Alias-only result is a separate diagnostic, not the original score.')


if __name__ == '__main__': main()
