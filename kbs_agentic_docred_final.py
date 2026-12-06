#!/usr/bin/env python3
"""Fixed DocRED completion: Simple uncapped/default, ARAG 16K/medium.
Requires unchanged original agentic runner, archive, audit and controlled probe.
Original strict predictions preserved; alias-normalized predictions exported separately.
"""
from __future__ import annotations
import argparse, copy, os, json
from pathlib import Path
from collections import Counter
import kbs_original_agentic_3shot_openrouter as orig
import kbs_agentic_docred_controlled_probe as probe
from kbs_agentic_docred_offline_audit import alias_map, normalized

VARIANT='cap16k_medium'

def same_or_write(path, data):
    if path.exists():
        if orig.read(path)!=data: raise RuntimeError(f'Checkpoint conflict: {path}')
    else: orig.write(path,data)

def validate_probe(items, source_protocol, archive, probe_dir):
    expected=dict(archive_sha=archive,source_protocol_sha=source_protocol,
                  probe_sha=orig.filehash(probe.__file__),
                  audit_sha=orig.filehash(Path(probe.__file__).with_name('kbs_agentic_docred_offline_audit.py')),
                  variant=VARIANT,rows=[it['row_sha'] for it in items],
                  original_request_hashes=[it['original_request_sha'] for it in items])
    if orig.read(probe_dir/'protocol.json')!=expected: raise RuntimeError('Probe protocol mismatch')
    out=[]
    for item in items:
        body=probe.body_for(item['body'],VARIANT)
        saved=orig.read(probe_dir/'rows'/f'{item["index"]:06d}-{item["row_sha"][:24]}.json')
        check=dict(row_sha=item['row_sha'],original_request_sha=item['original_request_sha'],request_sha=orig.digest(body),body=body)
        if any(saved.get(k)!=v for k,v in check.items()): raise RuntimeError('Probe row mismatch')
        if not saved.get('response',{}).get('choices'): raise RuntimeError('Missing probe response')
        out.append((item,saved))
    return out,orig.digest(expected)

def seed_arag(source,dest,items,source_protocol,new_protocol):
    for item,saved in items:
        name=f'{item["index"]:06d}-{item["row_sha"][:24]}'
        old=source/'rows'/name; new=dest/'rows'/name
        for context in item['original_record']['contexts']:
            data=orig.read(old/(context+'.json'))
            if data['protocol_sha']!=source_protocol or data['row_sha']!=item['row_sha']: raise RuntimeError('Original context identity mismatch')
            same_or_write(new/(context+'.json'),dict(data,protocol_sha=new_protocol))
        same_or_write(new/'request.json',dict(protocol_sha=new_protocol,row_sha=item['row_sha'],body=saved['body']))
        same_or_write(new/'response.json',dict(request_sha=saved['request_sha'],response=saved['response'],attempts=saved['attempts']))

def alias_report(ctx,method,base,target,runner,Strategy,Aggregator,evaluate,strict_report,tune_indices):
    ident=ctx['ident'][method]; protocol=orig.digest(ident)
    aggs={k:Aggregator(ignore_labels={'null'}) for k in ('strict_all','alias_all','alias_no_demo','alias_no_pilot')}
    target.mkdir(parents=True,exist_ok=True)
    predfile=target/'predictions_alias.jsonl';tmp=predfile.with_suffix('.tmp');details=[];stats=Counter()
    with tmp.open('w',encoding='utf8') as f:
        for i,d in ctx['pop']:
            h=orig.digest(d);rd=base/'rows'/f'{i:06d}-{h[:24]}'
            rec=orig.read(rd/'record.json');req=orig.read(rd/'request.json');res=orig.read(rd/'response.json')
            for x in (rec,req):
                if x['protocol_sha']!=protocol or x['row_sha']!=h:raise RuntimeError('Row identity mismatch')
            if rec['index']!=i or rec['document_id']!=orig.did(d) or len(rec['trace'])!=1:raise RuntimeError('Record identity mismatch')
            tr=rec['trace'][0]
            if not res['request_sha']==tr['request_sha']==orig.digest(req['body']):raise RuntimeError('Request identity mismatch')
            b=req['body']
            if method=='arag':
                if b.get('max_tokens')!=16384 or b.get('reasoning')!={'effort':'medium'} or b['provider'].get('require_parameters') is not True:raise RuntimeError('ARAG transport mismatch')
            elif 'max_tokens' in b or 'reasoning' in b:raise RuntimeError('Simple transport mismatch')
            answer=(res['response']['choices'][0].get('message') or {}).get('content') or ''
            if answer!=tr['raw_answer']:raise RuntimeError('Response identity mismatch')
            labels=runner._augment_docred_relation_types(runner._determine_relation_types_for_doc(d,cli_relation_types=None),ctx['relinfo'])
            strategy=Strategy.__new__(Strategy);raw=strategy._extract_json_object(answer)
            strict=normalized(strategy,method,raw,labels,d)
            if strict!=rec['pred_relations']:raise RuntimeError('Original strict prediction mismatch')
            mapped,counts=alias_map(raw,labels);stats.update(counts)
            alias=normalized(strategy,method,mapped,labels,d)
            gold=d['relations'];demo=orig.did(d) in ctx['demos'];pilot=i in tune_indices
            for name,p in [('strict_all',strict),('alias_all',alias),('alias_no_demo',alias),('alias_no_pilot',alias)]:
                if name=='alias_no_demo' and demo or name=='alias_no_pilot' and (pilot or demo):continue
                aggs[name].update(gold_relations=gold,pred_relations=p)
            one=Aggregator(ignore_labels={'null'});one.update(gold_relations=gold,pred_relations=alias)
            details.append(dict(index=i,document_id=orig.did(d),row_sha=h,demo=demo,pilot=pilot,counts=one.compute_metrics()['counts']))
            f.write(json.dumps(dict(d,pred_relations=alias),ensure_ascii=False)+'\n')
    os.replace(tmp,predfile)
    metrics={k:v.compute_metrics() for k,v in aggs.items()}
    official=evaluate(gold_path=ctx['data'],pred_path=predfile,doc_type_filter=ctx['typ'],ignore_labels=['null'])
    for k in ('tp','fp','fn'):
        if metrics['strict_all']['counts'][k]!=strict_report['official']['counts'][k] or metrics['alias_all']['counts'][k]!=official['counts'][k]:raise RuntimeError('Evaluator counts mismatch')
    if official['counts']['num_docs_eval']!=len(ctx['pop']) or official['counts']['num_docs_missing_gold']!=0:raise RuntimeError('Evaluator population mismatch')
    result=dict(method=method,configuration='original_uncapped_default' if method=='simple' else VARIANT,source_protocol_sha=protocol,n_docs=len(ctx['pop']),metrics=metrics,official_alias=official,alias_diagnostics=dict(stats),strict_run=strict_report,pilot_rows=sorted(tune_indices))
    orig.write(target/'per_document.json',details);orig.write(target/'metrics.json',result)
    for name,m in metrics.items():
        v=m['micro'];c=m['counts'];print(f'{method} {name}: F1={100*v["f1"]:.4f}% P={100*v["precision"]:.4f}% R={100*v["recall"]:.4f}% TP={c["tp"]} FP={c["fp"]} FN={c["fn"]}',flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--methods',choices=['all','simple','arag'],default='all');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--execute',action='store_true');a=p.parse_args();a.sample='all'
    if min(a.workers,a.batch)<1:p.error('workers/batch must be positive')
    repo=Path.cwd();archive=orig.verify()
    import yaml,fcntl
    from ragtree.processing.orchestrators import relations_runner as runner
    from ragtree.kg.local_graphstore import LocalGraphStore
    from ragtree.ontologies.retrieval.subontology import OntologyGraphCache
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    from ragtree.evaluation.relations.runner import evaluate_relations
    from ragtree.processing.rag.strategies.agentic_hybrid_relations import AgenticHybridRelationStrategy
    from ragtree.processing.rag.strategies.langgraph_agentic_simple_relations import LangGraphAgenticSimpleRelationStrategy
    cfg=yaml.safe_load((orig.ARCH/'configs/default.yaml').read_text(encoding='utf8'))
    hybrid=orig.load_module('archived_agentic_hybrid_launcher',orig.ARCH/'scripts/run_agentic_hybrid_relations.py');builder=orig.load_module('archived_agentic_kg_builder',orig.ARCH/'scripts/build_kg_from_preprocessed.py')
    parent=repo/'results/kbs_provider_ab';root=parent/'original_agentic_3shot_v1';final=parent/'agentic_docred_final_v1';root.mkdir(parents=True,exist_ok=True);final.mkdir(parents=True,exist_ok=True)
    methods=['simple','arag'] if a.methods=='all' else [a.methods];classes={'simple':LangGraphAgenticSimpleRelationStrategy,'arag':AgenticHybridRelationStrategy}
    key=os.getenv('OPENROUTER_API_KEY');original_body=orig.request_body
    if a.execute and not key:raise RuntimeError('OPENROUTER_API_KEY missing')
    with (root/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ctx=orig.prepare(repo,'docred_causal',methods,cfg,runner,hybrid,builder,LocalGraphStore,archive,root)
        configs={};pilots=ctx['pop'][:20]
        for method in methods:
            items,demos,source_protocol=probe.load_items(repo,root/'docred_causal',method,pilots,archive,runner,ctx['relinfo'])
            base=root/'docred_causal'/method
            if method=='arag':
                cached,probe_protocol=validate_probe(items,source_protocol,archive,parent/'agentic_docred_controlled_probe_v1'/'arag'/VARIANT)
                base=final/'arag'/'generation'
                ident=copy.deepcopy(ctx['ident'][method]);ident['source_protocol_sha']=source_protocol;ident['probe_protocol_sha']=probe_protocol;ident['final_runner_sha']=orig.filehash(__file__);ident['transport']=dict(ident['transport'],max_tokens=16384,reasoning={'effort':'medium'},provider=dict(orig.PROVIDER,require_parameters=True));ctx['ident'][method]=ident
                if (base/'protocol.json').exists() and orig.read(base/'protocol.json')!=ident:raise RuntimeError('Final ARAG protocol mismatch')
                configs[method]=(base,items,cached,source_protocol)
            else:configs[method]=(base,items,None,source_protocol)
            dry=copy.copy(a);dry.execute=False
            orig.run(ctx,method,dry,base,None,runner,RelationEvalAggregator,evaluate_relations);OntologyGraphCache._cache.clear()
        print('PREFLIGHT PASS: fixed configurations; 20 reusable responses per method; no further tuning',flush=True)
        if not a.execute:return
        summary=orig.read(final/'summary.json') if (final/'summary.json').exists() else {}
        for method in methods:
            base,items,cached,source_protocol=configs[method]
            try:
                if method=='arag':
                    same_or_write(base/'protocol.json',ctx['ident'][method]);seed_arag(root/'docred_causal'/'arag',base,cached,source_protocol,orig.digest(ctx['ident'][method]));orig.request_body=lambda messages:probe.body_for(original_body(messages),VARIANT)
                strict=orig.run(ctx,method,a,base,key,runner,RelationEvalAggregator,evaluate_relations)
                summary[method]=alias_report(ctx,method,base,final/method/'eval_998',runner,classes[method],RelationEvalAggregator,evaluate_relations,strict,{i for i,_ in pilots});orig.write(final/'summary.json',summary)
            finally:orig.request_body=original_body;OntologyGraphCache._cache.clear()
        print('DOCRED FINAL COMPLETE:',final/'summary.json',flush=True)

if __name__=='__main__':main()
