#!/usr/bin/env python3
"""DocRED only: replay verified original pilot prompts, three bounded variants.
No retrieval, no modification to original checkpoints. No full benchmark selection.
Requires original agentic runner, archive, and offline audit script.
"""
from __future__ import annotations
import argparse, copy, os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import kbs_original_agentic_3shot_openrouter as orig
from kbs_agentic_docred_offline_audit import alias_map, normalized

VARIANTS = ('cap16k_default', 'cap16k_low', 'cap16k_medium')


def body_for(body, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if body.get('model') != orig.MODEL or body.get('temperature') != 0.0 or 'max_tokens' in body or 'reasoning' in body:
        raise RuntimeError('Unexpected original request configuration')
    result = copy.deepcopy(body)
    result['max_tokens'] = 16384
    result['provider']['require_parameters'] = True
    if variant != 'cap16k_default':
        result['reasoning'] = {'effort': variant.split('_')[-1]}
    assert result['messages'] == body['messages']
    return result


def score(rows, strategy_class, method, aggregator, demos):
    aggs = {name: aggregator(ignore_labels={'null'}) for name in ('strict_all','alias_all','strict_no_demo','alias_no_demo')}
    stats, usage, providers, reasons = Counter(), Counter(), Counter(), Counter()
    details=[]
    for item, response in rows:
        doc, labels = item['doc'], item['labels']
        choice = response['choices'][0]
        answer = (choice.get('message') or {}).get('content') or ''
        if not isinstance(answer,str): raise RuntimeError('Non-string content')
        strategy = strategy_class.__new__(strategy_class)
        raw = strategy._extract_json_object(answer)
        strict = normalized(strategy, method, raw, labels, doc)
        mapped, counts = alias_map(raw, labels)
        alias = normalized(strategy, method, mapped, labels, doc)
        if response is item['original_response'] and strict != item['original_record']['pred_relations']:
            raise RuntimeError('Original prediction mismatch')
        is_demo = orig.did(doc) in demos
        for name,pred in [('strict',strict),('alias',alias)]:
            aggs[name+'_all'].update(gold_relations=doc['relations'],pred_relations=pred)
            if not is_demo: aggs[name+'_no_demo'].update(gold_relations=doc['relations'],pred_relations=pred)
        stats.update(counts);stats['docs']+=1;stats['demo_docs']+=is_demo
        stats['empty']+=not bool(answer.strip());stats['parse_failed']+=not isinstance(raw,dict)
        reason=str(choice.get('finish_reason'));reasons[reason]+=1
        stats['truncated']+=reason=='length';stats['provider_errors']+=reason=='error'
        providers[str(response.get('provider'))]+=1
        u=response.get('usage') or {}
        for k in ('prompt_tokens','completion_tokens','total_tokens','cost'):
            if isinstance(u.get(k),(float,int)):usage[k]+=u[k]
            else:stats['missing_'+k]+=1
        rt=(u.get('completion_tokens_details') or {}).get('reasoning_tokens')
        if isinstance(rt,(float,int)):usage['reasoning_tokens']+=rt
        else:stats['missing_reasoning_tokens']+=1
        per=aggregator(ignore_labels={'null'});per.update(gold_relations=doc['relations'],pred_relations=alias)
        details.append(dict(index=item['index'],document_id=orig.did(doc),demo=is_demo,finish_reason=reason,parse_ok=isinstance(raw,dict),counts=per.compute_metrics()['counts']))
    return dict(metrics={k:v.compute_metrics() for k,v in aggs.items()},diagnostics=dict(stats),usage=dict(usage),providers=dict(providers),finish_reasons=dict(reasons),per_document=details)


def load_items(repo, root, method, pop, archive, runner, relinfo):
    base=root/method; ident=orig.read(base/'protocol.json')
    assert ident['archive_sha']==archive and ident['runner_sha']==orig.filehash(orig.__file__)
    assert ident['dataset']=='docred_causal' and ident['method']==orig.METHODS[method] and len(ident['shots'])==3
    for p,h in ident['artifacts'].items(): assert orig.filehash(repo/p)==h, p
    protocol=orig.digest(ident);demos={s['id'] for s in ident['shots']};items=[]
    for index,doc in pop:
        h=orig.digest(doc);rd=base/'rows'/f'{index:06d}-{h[:24]}'
        rec=orig.read(rd/'record.json');req=orig.read(rd/'request.json');res=orig.read(rd/'response.json')
        assert rec['index']==index and rec['document_id']==orig.did(doc)
        for r in (rec,req): assert r['protocol_sha']==protocol and r['row_sha']==h
        assert len(rec['trace'])==1 and res['request_sha']==rec['trace'][0]['request_sha']==orig.digest(req['body'])
        response=res['response'];choice=response['choices'][0]
        assert ((choice.get('message') or {}).get('content') or '')==rec['trace'][0]['raw_answer']
        labels=runner._augment_docred_relation_types(runner._determine_relation_types_for_doc(doc,cli_relation_types=None),relinfo)
        items.append(dict(index=index,doc=doc,labels=labels,body=req['body'],original_response=response,original_record=rec,row_sha=h,original_request_sha=res['request_sha']))
    return items,demos,protocol


def run_probe(items, variant, dest, key, workers, batch, identity, post=orig.post):
    protocol_file=dest/'protocol.json'
    if protocol_file.exists() and orig.read(protocol_file)!=identity:raise RuntimeError('Probe protocol mismatch; no overwrite')
    orig.write(protocol_file,identity)
    def work(item):
        body=body_for(item['body'],variant); h=orig.digest(body)
        path=dest/'rows'/f'{item["index"]:06d}-{item["row_sha"][:24]}.json'
        expected=dict(row_sha=item['row_sha'],original_request_sha=item['original_request_sha'],request_sha=h,body=body)
        if path.exists():
            saved=orig.read(path)
            if any(saved.get(k)!=v for k,v in expected.items()):raise RuntimeError('Probe checkpoint mismatch')
            return saved['response']
        response,attempts=post(body,key)
        # An empty content or finish=length/error is a measured outcome, not a reason to cherry-pick retries.
        orig.write(path,dict(expected,response=response,attempts=attempts))
        return response
    results={}
    for pos in range(0,len(items),batch):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(work,it):it['index'] for it in items[pos:pos+batch]}
            errors=[]
            for f in as_completed(futures):
                try:results[futures[f]]=f.result()
                except Exception as exc:errors.append((futures[f],repr(exc)))
        print(f'{variant}: saved/reused {len(results)}/{len(items)}; errors={len(errors)}',flush=True)
        if errors:raise RuntimeError(f'Resume same command; errors={errors[:5]}')
    return [(it,results[it['index']]) for it in items]


def print_report(method, variant, report):
    print(f'=== {method}/{variant} ===')
    for name,m in report['metrics'].items():
        v=m['micro'];c=m['counts']
        print(f'{name}: F1={100*v["f1"]:.4f}% P={100*v["precision"]:.4f}% R={100*v["recall"]:.4f}% TP={c["tp"]} FP={c["fp"]} FN={c["fn"]}')
    print('diagnostics:',orig.canon(report['diagnostics']),'finish:',orig.canon(report['finish_reasons']),'usage:',orig.canon(report['usage']),'providers:',orig.canon(report['providers']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--methods',choices=['all','simple','arag'],default='all');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if min(a.workers,a.batch)<1:p.error('workers/batch must be positive')
    repo=Path.cwd();archive=orig.verify()
    import yaml, fcntl
    from ragtree.processing.orchestrators import relations_runner as runner
    from ragtree.processing.rag.strategies.agentic_hybrid_relations import AgenticHybridRelationStrategy
    from ragtree.processing.rag.strategies.langgraph_agentic_simple_relations import LangGraphAgenticSimpleRelationStrategy
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    cfg=yaml.safe_load((orig.ARCH/'configs/default.yaml').read_text(encoding='utf8'));relinfo=runner._load_docred_rel_info(cfg)
    if not isinstance(relinfo,dict) or not relinfo:raise RuntimeError('Missing DocRED schema')
    docs=orig.rows(repo/cfg['datasets']['preprocessed']['docred_causal']);pop=[(i,d) for i,d in enumerate(docs) if runner._doc_type_matches(d,'dev')]
    if len(pop)!=998:raise RuntimeError('DocRED population mismatch')
    pop=pop[:20];source=repo/'results/kbs_provider_ab/original_agentic_3shot_v1/docred_causal';root=repo/'results/kbs_provider_ab/agentic_docred_controlled_probe_v1'
    methods={'simple':LangGraphAgenticSimpleRelationStrategy,'arag':AgenticHybridRelationStrategy};methods={k:v for k,v in methods.items() if a.methods in ('all',k)}
    inputs={}
    for meth,cls in methods.items():
        items,demos,protocol=load_items(repo,source,meth,pop,archive,runner,relinfo)
        baseline=score([(it,it['original_response']) for it in items],cls,meth,RelationEvalAggregator,demos)
        print_report(meth,'cached_uncapped_baseline',baseline);inputs[meth]=(items,demos,protocol,baseline)
        for it in items:
            for v in VARIANTS:body_for(it['body'],v)
    print(f'PREFLIGHT PASS: {len(methods)*len(VARIANTS)*20} new logical evaluations; original prompts frozen; 20 rows per method (demo-excluded metrics also reported).',flush=True)
    if not a.execute:return
    key=os.environ.get('OPENROUTER_API_KEY');
    if not key:raise RuntimeError('OPENROUTER_API_KEY missing')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        summary=orig.read(root/'summary.json') if (root/'summary.json').exists() else {}
        for meth,cls in methods.items():
            items,demos,protocol,baseline=inputs[meth];summary[meth]={'cached_uncapped_baseline':baseline}
            for variant in VARIANTS:
                dest=root/meth/variant
                identity=dict(archive_sha=archive,source_protocol_sha=protocol,probe_sha=orig.filehash(__file__),audit_sha=orig.filehash(Path(__file__).with_name('kbs_agentic_docred_offline_audit.py')),variant=variant,rows=[it['row_sha'] for it in items],original_request_hashes=[it['original_request_sha'] for it in items])
                result=run_probe(items,variant,dest,key,a.workers,a.batch,identity)
                report=score(result,cls,meth,RelationEvalAggregator,demos);orig.write(dest/'metrics.json',report);summary[meth][variant]=report;print_report(meth,variant,report)
                orig.write(root/'summary.json',summary)
        print('PROBE COMPLETE:',root/'summary.json',flush=True)

if __name__=='__main__': main()
