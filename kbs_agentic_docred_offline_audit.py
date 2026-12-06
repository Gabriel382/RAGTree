#!/usr/bin/env python3
"""Read-only DocRED audit for original ARAG and SimpleAgenticRAG (*) checkpoints."""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import kbs_original_agentic_3shot_openrouter as original


def alias_map(raw, labels):
    """Only exact labels or unambiguous bare Wikidata PIDs; no gold-pair matching."""
    by_pid = defaultdict(set)
    allowed = set(labels)
    for label in labels:
        m = re.fullmatch(r'(P\d+)\s*:\s*.+', label)
        if m:
            by_pid[m.group(1)].add(label)
    result, counts = {}, Counter()
    for key, pairs in (raw or {}).items():
        if not isinstance(pairs, list):
            counts['non_list_keys'] += 1
            continue
        if key in allowed:
            target = key
            counts['exact_keys'] += 1
        elif re.fullmatch(r'P\d+', key) and len(by_pid[key]) == 1:
            target = next(iter(by_pid[key]))
            counts['mapped_keys'] += 1
            counts['mapped_pairs'] += len(pairs)
        else:
            counts['ambiguous_keys' if len(by_pid.get(key, ())) > 1 else 'unknown_keys'] += 1
            counts['unmapped_pairs'] += len(pairs)
            continue
        result.setdefault(target, []).extend(pairs)
    return result, counts


def normalized(strategy, method, raw, labels, doc):
    raw = raw if isinstance(raw, dict) else {}
    if method == 'simple':
        return strategy._normalize_pred_endpoints_to_entity_ids(
            raw, entity_ids=strategy._all_entity_ids(doc), relation_types=labels)
    return strategy._normalize_relation_dict(raw, labels)


def audit_method(repo, base, pop, method, runner, relinfo, Strategy, Aggregator, triples, archive):
    protocol_file = base / 'protocol.json'
    ident = original.read(protocol_file)
    assert ident['archive_sha'] == archive, 'Archive identity mismatch'
    assert ident['runner_sha'] == original.filehash(original.__file__), 'Runner identity mismatch'
    assert ident['dataset'] == 'docred_causal' and ident['method'] == original.METHODS[method]
    assert ident['population'] == 998 and len(ident['shots']) == 3
    for path, digest in ident['artifacts'].items():
        assert original.filehash(repo / path) == digest, f'Artifact mismatch: {path}'
    protocol = original.digest(ident)
    strategy = Strategy.__new__(Strategy)
    aggs = {name: Aggregator(ignore_labels={'null'}) for name in ('strict', 'alias_only')}
    stats, finishes, providers, key_counts, empty_finishes = (Counter() for _ in range(5))
    missing = []
    per_row = []
    for i, doc in pop:
        row_sha = original.digest(doc)
        rd = base / 'rows' / f'{i:06d}-{row_sha[:24]}'
        if not (rd / 'record.json').is_file():
            missing.append(i)
            continue
        rec = original.read(rd / 'record.json')
        req = original.read(rd / 'request.json')
        res = original.read(rd / 'response.json')
        assert rec['index'] == i and rec['document_id'] == original.did(doc)
        for item in (req, rec):
            assert item['protocol_sha'] == protocol and item['row_sha'] == row_sha, f'Row identity mismatch: {rd}'
        assert len(rec['trace']) == 1
        tr = rec['trace'][0]
        assert res['request_sha'] == tr['request_sha'] == original.digest(req['body']), f'Request hash mismatch: {rd}'
        choice = res['response']['choices'][0]
        msg = choice.get('message') or {}
        answer = msg.get('content') or ''
        assert answer == tr['raw_answer'] and choice.get('finish_reason') == tr['finish_reason']
        labels = runner._augment_docred_relation_types(runner._determine_relation_types_for_doc(doc, cli_relation_types=None), relinfo)
        raw = strategy._extract_json_object(answer)
        assert rec['parse_ok'] == isinstance(raw, dict), f'Parse status mismatch: {rd}'
        strict = normalized(strategy, method, raw, labels, doc)
        assert strict == rec['pred_relations'], f'Saved prediction differs from archived parser: {rd}'
        mapped, counts = alias_map(raw, labels)
        alias = normalized(strategy, method, mapped, labels, doc)
        stats.update(counts)
        stats['docs'] += 1
        stats['empty_content'] += not bool(answer.strip())
        stats['parse_failed'] += raw is None
        stats['nonempty_parse_failed'] += bool(answer.strip()) and raw is None
        finish = str(choice.get('finish_reason'))
        finishes[finish] += 1
        providers[str(res['response'].get('provider'))] += 1
        if not answer.strip():
            empty_finishes[finish] += 1
        details = (res['response'].get('usage') or {}).get('completion_tokens_details') or {}
        reasoning = details.get('reasoning_tokens')
        if isinstance(reasoning, (int, float)):
            stats['reasoning_tokens'] += reasoning
            stats['reasoning_tokens_reported_docs'] += 1
        usage = res['response'].get('usage') or {}
        for name in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cost'):
            if isinstance(usage.get(name), (int, float)):
                stats[name] += usage[name]
        entities = set((doc.get('entities') or {}).keys())
        raw_t = triples(raw or {}, ignore_labels={'null'})
        mapped_t = triples(mapped, ignore_labels={'null'})
        strict_t = triples(strict, ignore_labels={'null'})
        alias_t = triples(alias, ignore_labels={'null'})
        stats['raw_unique_pairs'] += len(raw_t)
        stats['mapped_unique_pairs_before_endpoint_filter'] += len(mapped_t)
        stats['strict_unique_pairs'] += len(strict_t)
        stats['alias_unique_pairs'] += len(alias_t)
        stats['raw_pairs_but_strict_zero_docs'] += bool(raw_t and not strict_t)
        stats['alias_new_pairs'] += len(alias_t - strict_t)
        stats['mapped_invalid_endpoint_pairs'] += sum(h not in entities or t not in entities for _, h, t in mapped_t)
        stats['alias_invalid_endpoint_pairs_retained'] += sum(h not in entities or t not in entities for _, h, t in alias_t)
        stats['mapped_pairs_removed_by_original_normalizer'] += len(mapped_t - alias_t)
        stats['request_with_explicit_max_tokens'] += 'max_tokens' in req['body']
        for k, v in (raw or {}).items():
            if isinstance(v, list) and v:
                key_counts[k] += len(v)
        gold = doc['relations']
        gold_t = triples(gold, ignore_labels={'null'})
        for name, pred in [('strict', strict), ('alias_only', alias)]:
            aggs[name].update(gold_relations=gold, pred_relations=pred)
        per_row.append(dict(index=i, document_id=original.did(doc), finish_reason=finish,
                            content_chars=len(answer), reasoning_tokens=reasoning,
                            completion_tokens=usage.get('completion_tokens'), parse_ok=raw is not None,
                            gold=len(gold_t), raw=len(raw_t), strict=len(strict_t), alias=len(alias_t),
                            strict_tp=len(strict_t & gold_t), alias_tp=len(alias_t & gold_t),
                            raw_keys=list((raw or {}).keys())[:8]))
    if missing:
        raise RuntimeError(f'{method}: missing {len(missing)} checkpoints (first indices {missing[:10]}); use --sample matching completed run')
    report = original.read(base / f'eval_{len(pop)}' / 'metrics.json')
    assert report['protocol_sha'] == protocol and report['n_docs'] == len(pop)
    print(f'\n=== {method.upper()} DOCRED: {len(pop)} matched rows ===')
    for name, agg in aggs.items():
        m = agg.compute_metrics(); c=m['counts']; v=m['micro']
        if name == 'strict':
            assert all(c[k] == report['official']['counts'][k] for k in ('tp','fp','fn')), 'Original report mismatch'
        print(f'{name}: F1={100*v["f1"]:.4f}% P={100*v["precision"]:.4f}% R={100*v["recall"]:.4f}% TP={c["tp"]} FP={c["fp"]} FN={c["fn"]}')
    print('COUNTS:', original.canon(dict(stats)))
    print('FINISH REASONS:', original.canon(dict(finishes)))
    print('EMPTY BY FINISH:', original.canon(dict(empty_finishes)))
    print('PROVIDERS:', original.canon(dict(providers)))
    print('TOP RAW NONEMPTY LABELS:', original.canon(key_counts.most_common(20)))
    print('PER DOCUMENT:')
    for row in per_row:
        print(original.canon(row))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample', default='20')
    p.add_argument('--methods', choices=['all','arag','simple'], default='all')
    a = p.parse_args()
    if a.sample != 'all' and (not a.sample.isdecimal() or not 1 <= int(a.sample) <= 998):
        p.error('sample must be all or an integer from 1 to 998')
    repo = Path.cwd()
    archive = original.verify()
    import yaml
    from ragtree.processing.orchestrators import relations_runner as runner
    from ragtree.processing.rag.strategies.agentic_hybrid_relations import AgenticHybridRelationStrategy
    from ragtree.processing.rag.strategies.langgraph_agentic_simple_relations import LangGraphAgenticSimpleRelationStrategy
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator, relations_to_triples
    cfg = yaml.safe_load((original.ARCH / 'configs/default.yaml').read_text(encoding='utf8'))
    relinfo = runner._load_docred_rel_info(cfg)
    docs = original.rows(repo / cfg['datasets']['preprocessed']['docred_causal'])
    pop = [(i, d) for i, d in enumerate(docs) if runner._doc_type_matches(d, 'dev')]
    assert len(pop) == 998, 'Unexpected DocRED population'
    if a.sample != 'all':
        pop = pop[:int(a.sample)]
    print('READ-ONLY: no API, no graph or web retrieval, no checkpoint modifications.')
    root = repo / 'results/kbs_provider_ab/original_agentic_3shot_v1/docred_causal'
    methods = {'simple': LangGraphAgenticSimpleRelationStrategy, 'arag': AgenticHybridRelationStrategy}
    for method, strategy in methods.items():
        if a.methods in ('all', method):
            audit_method(repo, root / method, pop, method, runner, relinfo, strategy, RelationEvalAggregator, relations_to_triples, archive)
    print('\nAUDIT COMPLETE. Alias-only scores are separate diagnostics; no generated predictions changed.')


if __name__ == '__main__':
    main()
