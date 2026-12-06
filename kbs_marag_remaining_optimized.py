#!/usr/bin/env python3
"""Transfer the locked DocRED MARAG configuration to four other datasets.
Uses the existing final tuning module and its SHA-verified archived RAGTree.
No tuning; no changes to DocRED. Original runtime script dataset specs retained.
"""
from __future__ import annotations
import argparse, copy, importlib.util, json, os, sys, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import kbs_marag_docred_tune_final as common

# Source: original scripts/run_missing_marag_runtime_co2.py, MISSING_MARAG_SPECS.
# That file explicitly describes the specs as inferred from agentic.ipynb.
# dataset -> (population, ontology, KG/shot type, KG limit, historical F1)
SPECS = {
    'eventstoryline': (443, 'owltime', 'full', 10, 7.31),
    'fincausal': (967, 'fibocoreplus', 'train.csv', None, 97.12),
    'causalbank': (1080, 'wordnetfull', 'resulted_from', None, 27.71),
    'maven_ere': (3516, 'EventKG', 'train', None, 6.93),
}
NAME = 'asym_16_8_4'
SETTING = {'caps': {'base':16384,'gap':8192,'verifier':4096},'effort':None,
           'rounds':1,'kg':'historical','gap':True,'verifier':True,'alias':True,'web':True}
ROLES = ['base','gap','verifier']
# Pinned to the actual supplied final runner; not a new inference implementation.
FINAL_RUNNER_SHA256 = '33e8ee260da9132ed0ebd08dd9ff7a15a384f91d046548afc749462ce5995eea'


def filehash(p):
    return common.sha(Path(p).read_bytes())


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod


def rowid(i,d):
    # Row index avoids collisions for datasets with repeated document IDs/rows.
    return f'{i:05d}-{common.rid(d)}'


def check_kg(path,data,ds,typ,limit,builder,Graph):
    payload=common.read(path)
    if payload.get('dataset_key')!=ds or payload.get('params')!=dict(doc_types=typ,skip=0,limit=limit):
        raise RuntimeError(f'{ds}: unexpected KG metadata')
    graph=Graph(); source_ids=set(); n=nt=0
    for d in builder._iter_docs(data,doc_types=[typ],skip=0,limit=limit):
        n+=1; source_ids.add(common.did(d))
        for eid,ent in (d.get('entities') or {}).items():
            if isinstance(eid,str) and isinstance(ent,dict):
                graph.upsert_node(eid,{'type':ent.get('type'),'mentions':ent.get('mentions',[])})
        for h,r,t,meta in builder._extract_triples_from_doc(d):
            graph.add_edge(h,r,t,meta);nt+=1
    stats=dict(num_docs=n,num_triples=nt,num_nodes=len(graph._nodes),num_edges=len(graph._edges))
    if not n or payload.get('stats')!=stats or payload.get('graph')!=graph.to_dict():
        raise RuntimeError(f'{ds}: historical KG differs from archived original builder')
    return source_ids,stats


def verify_locked_config(repo):
    if filehash(common.__file__)!=FINAL_RUNNER_SHA256:
        raise RuntimeError('Final DocRED runner SHA mismatch; use the exact kbs_marag_docred_tune_final.py previously supplied.')
    if common.settings(NAME)!=SETTING:
        raise RuntimeError('Unexpected settings in final tuning runner')
    root=repo/'results/kbs_provider_ab/marag_docred_tuning_v1'
    lock=common.read(root/'selected.json'); protocol=common.read(root/'protocol.json')
    if lock.get('winner')!=NAME or lock.get('tuning_n')!=80 or lock.get('protocol_sha')!=common.sha(protocol):
        raise RuntimeError('DocRED locked winner/protocol does not match expected configuration')
    if protocol.get('extra_settings',{}).get(NAME)!=SETTING:
        raise RuntimeError('Locked protocol settings differ')
    print('DOCRED LOCK VERIFIED:',NAME,common.canon(SETTING),flush=True)
    return common.sha(lock)


def prepare(repo,ds,cfg,launcher,builder,Graph,archive_hash,lockhash):
    expected,onto,typ,limit,historical=SPECS[ds]
    data=repo/cfg['datasets']['preprocessed'][ds]
    links=repo/f'data/preprocessed/{ds}_olink_llm_embedding_onto_{onto}.jsonl'
    kg=repo/f'data/kg/{ds}__types={typ}_skip=0_limit={limit}__kg.json'
    ttl=repo/cfg['ontology'][onto]
    for p in (data,links,kg,ttl):
        if not p.is_file():raise RuntimeError('Missing historical artifact: '+str(p))
    docs=common.rows(data)
    if len(docs)!=expected:raise RuntimeError(f'{ds}: expected {expected} rows, got {len(docs)}')
    if any(not common.did(d) or not isinstance(d.get('relations'),dict) for d in docs):
        raise RuntimeError(f'{ds}: invalid doc ID or relation dictionary')
    shots=launcher._collect_few_shots(data,shot_type=typ,shot_num=3,shot_doc_types='all',shot_skip=0,shot_limit=None)
    if len(shots)!=3:raise RuntimeError(f'{ds}: expected 3 examples, got {len(shots)}')
    source_ids,stats=check_kg(kg,data,ds,typ,limit,builder,Graph)
    linksmap=launcher._load_ontology_links_map(links)
    kgmap=launcher._load_kg_doc_triples(kg)
    demo_ids={common.did(d) for d in shots}
    population=list(enumerate(docs))
    ident={'archive':archive_hash,'runner':filehash(__file__),'docred_runner':FINAL_RUNNER_SHA256,
           'docred_lock':lockhash,'dataset':ds,'eval_type':'all','population':len(docs),'ontology':onto,
           'artifacts':{str(p.relative_to(repo)):filehash(p) for p in (data,links,kg,ttl)},
           'shot_rows':[common.rid(d) for d in shots],'shot_ids':[common.did(d) for d in shots],
           'setting':SETTING,'model':common.MODEL,'temperature':0.0,
           'provider':{'order':['coreweave','deepinfra'],'allow_fallbacks':True},
           'schema':'historical per-document gold keys; fallback when empty',
           'spec_provenance':'archived runtime script inferred configurations from notebooks'}
    base=repo/'results/kbs_provider_ab/marag_optimized_remaining_v1'/ds
    if (base/'protocol.json').exists() and common.read(base/'protocol.json')!=ident:
        raise RuntimeError(f'{ds}: checkpoint protocol mismatch; no overwrite')
    print(f'{ds}: {len(docs)} rows; ontology={onto}; KG verified {stats}; KG-source ID overlap={sum(common.did(d) in source_ids for d in docs)}; 3 shot rows, {len(demo_ids)} distinct IDs',flush=True)
    print('  examples:',[common.did(d) for d in shots],flush=True)
    return dict(ds=ds,docs=docs,population=population,shots=shots,source_ids=source_ids,demo_ids=demo_ids,
                linksmap=linksmap,kgmap=kgmap,ttl=ttl,onto=onto,data=data,base=base,ident=ident,historical=historical)


def make_adapter(Strategy, base, api_key):
    class Adapter(Strategy):
        def _init_llm_client(self):return None
        def _extract_json_object(self,text):
            obj=super()._extract_json_object(text)
            if hasattr(self,'diag'):
                self.diag['parse_failed']+=obj is None
                obj,n=common.normalize_aliases(obj,self.labels);self.diag['mapped_alias_keys']+=n
            return obj
        def _call_llm(self,messages):
            role=ROLES[len(self.trace)]
            body=common.request_for(messages,SETTING,role)
            h=common.sha(body);f=base/'calls'/self.rowid/(h+'.json')
            if f.exists():
                item=common.read(f)
                if item['request']!=body:raise RuntimeError('Call cache mismatch')
                self.diag['cached_calls']+=1
            else:
                item={'request':body,'response':common.post(body,api_key)};common.write(f,item);self.diag['new_calls']+=1
            data=item['response'];choice=data['choices'][0];msg=choice.get('message') or {};answer=msg.get('content')
            if isinstance(answer,list):answer='\n'.join(str(x.get('text','')) if isinstance(x,dict) else str(x) for x in answer)
            if answer is None:answer=msg.get('reasoning') or choice.get('text') or (choice.get('delta') or {}).get('content')
            if answer is None:raise RuntimeError('No usable model text in response')
            self.diag['llm_calls']+=1;self.diag['truncated_calls']+=choice.get('finish_reason')=='length';self.diag['empty_calls']+=not bool(str(answer).strip())
            for k,v in (data.get('usage') or {}).items():
                if k in ('prompt_tokens','completion_tokens','total_tokens','cost') and isinstance(v,(int,float)):self.usage[k]+=v
            self.trace.append({'request_hash':h,'role':role,'finish_reason':choice.get('finish_reason'),'raw_answer':str(answer),'response_path':str(f),'provider':data.get('provider'),'model':data.get('model'),'usage':data.get('usage')})
            return str(answer)
        def _ontology_context(self,doc):return self.contexts['ontology']
        def _kg_context(self,doc):return self.contexts['kg']
        def _web_context(self,doc):return self.contexts['web']
        def _wikidata_context(self,doc):return self.contexts['wikidata']
    return Adapter


def select_population(ctx,sample):
    if sample=='all':return ctx['population']
    n=int(sample)
    if not 1<=n<=len(ctx['population']):raise ValueError('sample outside dataset size')
    return ctx['population'][:n]


def run(ctx,a,Strategy,Params,Retriever,Aggregator,evaluate,llmc,api_key):
    ds=ctx['ds'];base=ctx['base'];pop=select_population(ctx,a.sample)
    retriever=Retriever(ontology_key=ctx['onto'],ttl_path=ctx['ttl'],include_unrestricted_properties=True,max_properties=None,max_classes=None,pick='candidates')
    Adapter=make_adapter(Strategy,base,api_key)
    def make():
        return Adapter(copy.copy(llmc),params=Params(max_llm_calls=10,enable_web=True,enable_wikidata=True,enable_gap_critic=True,enable_verifier=True,kg_max_triples=40,keep_debug=True),subontology_retriever=retriever,linking_method='llm_embedding',ontology_links_by_docid=ctx['linksmap'],kg_triples_by_docid=ctx['kgmap'])
    probe=make()
    kg_hits=sum(bool(probe._resolve_doc_kg_triples(d)) for d in ctx['docs'])
    onto_hits=sum(probe._resolve_doc_ontology_links(d) is not None for d in ctx['docs'])
    print(f'{ds}: usable historical KG context={kg_hits}/{len(ctx["docs"])}; ontology links={onto_hits}/{len(ctx["docs"])}; sample={len(pop)}',flush=True)
    if not a.execute:return None
    common.write(base/'protocol.json',ctx['ident'])
    lock=threading.Lock()
    def recordpath(i,d):return base/'records'/(rowid(i,d)+'.json')
    def readrecord(i,d):
        r=common.read(recordpath(i,d))
        if r.get('row_hash')!=common.rid(d) or r.get('row_id')!=rowid(i,d) or r.get('variant')!=NAME or r.get('protocol_sha')!=common.sha(ctx['ident']):
            raise RuntimeError('Record identity mismatch')
        return r
    def work(i,d):
        f=recordpath(i,d)
        if f.exists():return readrecord(i,d)
        s=make();s.rowid=rowid(i,d);s.trace=[];s.diag=Counter();s.usage=Counter();s.labels=s._infer_relation_types_from_doc(d)
        cf=base/'contexts'/(s.rowid+'.json')
        if cf.exists():s.contexts=common.read(cf)
        else:
            with lock:onto=Strategy._ontology_context(s,d)
            s.contexts={'ontology':onto,'kg':Strategy._kg_context(s,d),'web':Strategy._web_context(s,d),'wikidata':Strategy._wikidata_context(s,d)}
            common.write(cf,s.contexts)
        dd=copy.deepcopy(d);pred=s.predict_relations(dd,relation_types=s.labels,few_shots=ctx['shots'])
        result=dict(row_hash=common.rid(d),row_id=s.rowid,document_id=common.did(d),variant=NAME,protocol_sha=common.sha(ctx['ident']),pred_relations=pred,diagnostics=dict(s.diag),usage=dict(s.usage),trace=s.trace,debug=dd.get('_debug',{}))
        common.write(f,result);return result
    pending=[]
    for i,d in pop:
        if recordpath(i,d).exists():readrecord(i,d)
        else:pending.append((i,d))
    print(f'[{ds}] cached={len(pop)-len(pending)} pending={len(pending)}',flush=True)
    for i in range(0,len(pending),a.batch):
        batch=pending[i:i+a.batch];errs=[]
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs={pool.submit(work,j,d):rowid(j,d) for j,d in batch}
            for fut in as_completed(futs):
                try:fut.result()
                except Exception as e:errs.append((futs[fut],repr(e)))
        print(f'[{ds}] saved={len(batch)-len(errs)}/{len(batch)} errors={len(errs)}',flush=True)
        if errs:raise RuntimeError('Resume safe: '+repr(errs[:5]))
    records=[readrecord(i,d) for i,d in pop];docs=[d for _,d in pop]
    m=common.metrics(docs,records,Aggregator)
    subset=[(d,r) for d,r in zip(docs,records) if common.did(d) not in ctx['source_ids'] | ctx['demo_ids']]
    m['excluding_kg_source_and_demo_ids']=common.metrics([d for d,_ in subset],[r for _,r in subset],Aggregator) if subset else None
    m['kg_source_overlap']=sum(common.did(d) in ctx['source_ids'] for d in docs)
    m['demo_overlap']=sum(common.did(d) in ctx['demo_ids'] for d in docs)
    m['historical_f1']=ctx['historical'];m['final_settings']=SETTING;m['usable_kg_context_docs']=kg_hits;m['ontology_link_docs']=onto_hits
    byrole={role:dict(calls=0,truncated=0,empty=0) for role in ROLES};providers=Counter()
    for r in records:
        for t in r['trace']:
            role=t['role'];x=byrole[role];x['calls']+=1;x['truncated']+=t.get('finish_reason')=='length';x['empty']+=not bool(t.get('raw_answer','').strip());providers[t.get('provider') or 'not logged']+=1
    m['agent_call_diagnostics']=byrole;m['provider_counts']=dict(providers)
    target=base/f'eval_{len(pop)}';target.mkdir(parents=True,exist_ok=True);predfile=target/'predictions.jsonl';tmp=predfile.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8') as f:
        for d,r in zip(docs,records):f.write(json.dumps(dict(d,pred_relations=r['pred_relations']),ensure_ascii=False)+'\n')
    os.replace(tmp,predfile)
    off=evaluate(gold_path=ctx['data'],pred_path=predfile,doc_type_filter='all',ignore_labels=['null']);c=off['counts']
    if (c['tp'],c['fp'],c['fn'],c['num_docs_eval'])!=(m['tp'],m['fp'],m['fn'],len(pop)):raise RuntimeError(f'{ds}: archived evaluator mismatch')
    m['official_evaluator']=off;common.write(target/'metrics.json',m)
    print(f'=== FINISHED {ds} / MARAG {NAME}: {len(pop)}/{len(ctx["docs"])} MICRO-F1={m["f1"]:.4f}% P={m["precision"]:.4f}% R={m["recall"]:.4f}% TP={m["tp"]} FP={m["fp"]} FN={m["fn"]} ===',flush=True)
    print('  per-agent:',common.canon(byrole),'usage:',common.canon(m['usage']),'providers:',common.canon(dict(providers)),flush=True)
    s=m['excluding_kg_source_and_demo_ids'];print('  excluding KG-source/demo IDs:',f'{s["f1"]:.4f}% ({s["n_docs"]} docs)' if s else 'N/A',flush=True)
    print('  historical MARAG:',ctx['historical'],'report:',target/'metrics.json',flush=True)
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',default='all',help='all or comma-separated keys');p.add_argument('--sample',default='20');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.workers<1 or a.batch<1:p.error('workers/batch must be positive')
    ds=list(SPECS) if a.datasets=='all' else list(dict.fromkeys(x.strip() for x in a.datasets.split(',') if x.strip()))
    if not ds or any(x not in SPECS for x in ds):p.error('Unknown dataset; choose '+', '.join(SPECS))
    if a.sample!='all':
        try:n=int(a.sample)
        except ValueError:p.error('sample must be a positive integer or all')
        if not 1<=n<=min(SPECS[x][0] for x in ds):p.error('sample outside dataset size')
    repo=Path.cwd();archive=common.verify();lockhash=verify_locked_config(repo)
    import yaml
    from ragtree.processing.rag.strategies.marag_relations import MARagRelationStrategy,MARAGParams,StateGraph
    from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    from ragtree.evaluation.relations.runner import evaluate_relations
    from ragtree.kg.local_graphstore import LocalGraphStore
    if StateGraph is None:raise RuntimeError('Install langgraph in existing venv before MARAG')
    launcher=load_module('remaining_original_marag_launcher',common.ARCH/'scripts/run_marag_relations.py');builder=load_module('remaining_original_kg_builder',common.ARCH/'scripts/build_kg_from_preprocessed.py')
    cfg=yaml.safe_load((common.ARCH/'configs/default.yaml').read_text());llmc,_=launcher._build_llm_config(cfg,llm_section='marag',backend_override='openrouter',model_override=common.MODEL)
    print('MARAG locked transfer; no tuning. Preflight all requested historical artifacts before inference.',flush=True)
    contexts=[prepare(repo,d,cfg,launcher,builder,LocalGraphStore,archive,lockhash) for d in ds]
    # Verify all ontology files can be parsed and coverage calculated before paid inference.
    dry=argparse.Namespace(sample=a.sample,workers=a.workers,batch=a.batch,execute=False)
    for c in contexts:run(c,dry,MARagRelationStrategy,MARAGParams,SubOntologyRetriever,RelationEvalAggregator,evaluate_relations,llmc,None)
    print('PREFLIGHT ALL PASS; existing DocRED, KG and ontology files untouched.',flush=True)
    if not a.execute:return
    key=os.environ.get('OPENROUTER_API_KEY')
    if not key:raise RuntimeError('OPENROUTER_API_KEY missing')
    root=repo/'results/kbs_provider_ab/marag_optimized_remaining_v1';summary=root/('summary_all_completed.json' if a.sample=='all' else f'summary_sample_{int(a.sample)}_completed.json');reports=common.read(summary) if summary.exists() else {}
    for c in contexts:
        m=run(c,a,MARagRelationStrategy,MARAGParams,SubOntologyRetriever,RelationEvalAggregator,evaluate_relations,llmc,key);reports[c['ds']]=m;common.write(summary,reports)
    print('ALL REQUESTED DATASETS COMPLETE:',len(ds),'/',len(ds),flush=True)
    for d in ds:print(f'  {d}: {reports[d]["f1"]:.4f}%',flush=True)
    print('SUMMARY:',summary,flush=True)

if __name__=='__main__':main()
