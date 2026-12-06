#!/usr/bin/env python3
"""Bounded per-dataset MARAG search, original archived agents and evaluator.
Existing DocRED and transfer experiment files are read-only.
Selection uses a fixed source/demo-excluded cohort; final reports distinguish tuning rows.
"""
from __future__ import annotations
import argparse, copy, importlib.util, json, os, sys, threading, random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import kbs_marag_docred_tune_final as common

# Source: original scripts/run_missing_marag_runtime_co2.py, MISSING_MARAG_SPECS.
# That file explicitly describes the specs as inferred from agentic.ipynb.
# dataset -> (population, ontology, KG/shot type, KG limit, historical F1)
SPECS = {
    'fincausal': (967, 'fibocoreplus', 'train.csv', None, 97.12),
    'causalbank': (1080, 'wordnetfull', 'resulted_from', None, 27.71),
    'maven_ere': (3516, 'EventKG', 'train', None, 6.93),
}
# Prespecified candidates: original strict (*) and transferred DocRED winner, then
# a small budget / reasoning / verifier / KG diagnostic search. No new agent prompts.
def setting(caps, effort=None, verifier=True, alias=True, kg='historical'):
    return dict(caps=dict(zip(('base','gap','verifier'),caps)),effort=effort,
                rounds=1,kg=kg,gap=True,verifier=verifier,alias=alias,web=True)
ORIGINAL=setting((1024,1024,1024),alias=False)
TRANSFER=setting((16384,8192,4096))
CANDIDATES={
 'fincausal': {'original_1024':ORIGINAL,'docred_transfer':TRANSFER,
    '4k_default':setting((4096,4096,4096)),
    '4k_low':setting((4096,4096,4096),'low'),
    '4k_low_noverify':setting((4096,4096,4096),'low',False),
    '4k_low_kg':setting((4096,4096,4096),'low',kg='lexical')},
 'causalbank': {'original_1024':ORIGINAL,'docred_transfer':TRANSFER,
    '16k_16k_8k':setting((16384,16384,8192)),
    '16k_16k_noverify':setting((16384,16384,8192),verifier=False),
    '16k_16k_low':setting((16384,16384,8192),'low'),
    '16k_16k_low_kg':setting((16384,16384,8192),'low',kg='lexical')},
 'maven_ere': {'original_1024':ORIGINAL,'docred_transfer':TRANSFER,
    '16k_16k_8k':setting((16384,16384,8192)),
    '16k_16k_noverify':setting((16384,16384,8192),verifier=False),
    '16k_16k_low':setting((16384,16384,8192),'low'),
    '16k_16k_low_kg':setting((16384,16384,8192),'low',kg='lexical')},
}
TUNE_N=40
SEED=42
NAME='docred_transfer'
SETTING=TRANSFER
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
    if common.settings('asym_16_8_4')!=TRANSFER:
        raise RuntimeError('Unexpected settings in final tuning runner')
    root=repo/'results/kbs_provider_ab/marag_docred_tuning_v1'
    lock=common.read(root/'selected.json'); protocol=common.read(root/'protocol.json')
    if lock.get('winner')!='asym_16_8_4' or lock.get('tuning_n')!=80 or lock.get('protocol_sha')!=common.sha(protocol):
        raise RuntimeError('DocRED locked winner/protocol does not match expected configuration')
    if protocol.get('extra_settings',{}).get('asym_16_8_4')!=TRANSFER:
        raise RuntimeError('Locked protocol settings differ')
    print('DOCRED LOCK VERIFIED: asym_16_8_4',common.canon(TRANSFER),flush=True)
    return common.sha(lock)


def tuning_rows(pop, source_ids, demo_ids):
    # Group by doc ID, select one row per ID to avoid same-ID tuning/holdout overlap.
    candidates={}
    for i,d in pop:
        did=common.did(d)
        if did not in source_ids | demo_ids:
            candidates.setdefault(did,(i,d))
    if len(candidates)<TUNE_N:raise RuntimeError('Insufficient source/demo-excluded IDs')
    rng=random.Random(SEED)
    groups=[[],[]]
    for i,d in candidates.values():
        positive=any(isinstance(v,list) and len(v)>0 for k,v in d['relations'].items() if k!='null')
        groups[int(positive)].append((i,d))
    npos=round(TUNE_N*len(groups[1])/len(candidates))
    if groups[1]:npos=max(1,npos)
    if groups[0]:npos=min(TUNE_N-1,npos)
    npos=max(TUNE_N-len(groups[0]),min(npos,len(groups[1])))
    return sorted(rng.sample(groups[0],TUNE_N-npos)+rng.sample(groups[1],npos))

class LexicalKG(common.TrainingKG):
    """Use only the already verified historical graph, never query gold labels.
    Source-document IDs are denied KG context entirely; lexical matches are not verified identity.
    """
    def __init__(self, payload, source_ids):
        graph=payload['graph'];self.nodes=graph['nodes'];self.edges=graph['edges']
        self.source_ids=set(source_ids);self.bykey={};self.incident={};self.keys={}
        for i,e in enumerate(self.edges):
            if e['meta'].get('document_id') not in source_ids or e['meta'].get('source')!='gold':
                raise RuntimeError('Unexpected KG edge provenance')
            for eid in (e['head'],e['tail']):self.incident.setdefault(eid,set()).add(i)
        for eid in self.incident:
            keys=common.mention_keys(self.nodes.get(eid,{}));self.keys[eid]=keys
            for k in keys:self.bykey.setdefault(k,set()).add(eid)
    def retrieve(self,doc,limit=40):
        if common.did(doc) in self.source_ids:return []
        return super().retrieve(doc,limit)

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
    tune=tuning_rows(population,source_ids,demo_ids)
    tune_ids={common.did(d) for _,d in tune}
    ident={'archive':archive_hash,'runner':filehash(__file__),'docred_runner':FINAL_RUNNER_SHA256,
           'docred_lock':lockhash,'dataset':ds,'eval_type':'all','population':len(docs),'ontology':onto,
           'artifacts':{str(p.relative_to(repo)):filehash(p) for p in (data,links,kg,ttl)},
           'shot_rows':[common.rid(d) for d in shots],'shot_ids':[common.did(d) for d in shots],
           'candidates':CANDIDATES[ds],'tune_rows':[rowid(i,d) for i,d in tune],'tune_seed':SEED,'model':common.MODEL,'temperature':0.0,
           'provider':{'order':['coreweave','deepinfra'],'allow_fallbacks':True},
           'schema':'historical per-document gold keys; fallback when empty',
           'spec_provenance':'archived runtime script inferred configurations from notebooks'}
    base=repo/'results/kbs_provider_ab/marag_bounded_dataset_tuning_v1'/ds
    if (base/'protocol.json').exists() and common.read(base/'protocol.json')!=ident:
        raise RuntimeError(f'{ds}: checkpoint protocol mismatch; no overwrite')
    print(f'{ds}: {len(docs)} rows; ontology={onto}; KG verified {stats}; KG-source ID overlap={sum(common.did(d) in source_ids for d in docs)}; 3 shot rows, {len(demo_ids)} distinct IDs',flush=True)
    print('  examples:',[common.did(d) for d in shots],flush=True)
    return dict(ds=ds,docs=docs,population=population,shots=shots,source_ids=source_ids,demo_ids=demo_ids,
                linksmap=linksmap,kgmap=kgmap,ttl=ttl,onto=onto,data=data,base=base,ident=ident,historical=historical,tune=tune,tune_ids=tune_ids,lexical=LexicalKG(common.read(kg),source_ids))


def make_adapter(Strategy, base, api_key):
    class Adapter(Strategy):
        def _init_llm_client(self):return None
        def _extract_json_object(self,text):
            obj=super()._extract_json_object(text)
            if hasattr(self,'diag'):
                self.diag['parse_failed']+=obj is None
                if SETTING['alias']:
                    obj,n=common.normalize_aliases(obj,self.labels);self.diag['mapped_alias_keys']+=n
            return obj
        def _call_llm(self,messages):
            roles=['base','gap']+(['verifier'] if SETTING['verifier'] else [])
            role=roles[len(self.trace)]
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


def select_population(ctx,a):
    return ctx['tune'] if a.stage=='tune' else ctx['population']


def run(ctx,a,Strategy,Params,Retriever,Aggregator,evaluate,llmc,api_key):
    ds=ctx['ds'];base=ctx['base']/NAME;pop=select_population(ctx,a)
    shared=ctx['base']/'shared'
    ident=dict(ctx['ident'],variant=NAME,setting=SETTING)
    if (base/'protocol.json').exists() and common.read(base/'protocol.json')!=ident:raise RuntimeError('Variant protocol mismatch')
    retriever=Retriever(ontology_key=ctx['onto'],ttl_path=ctx['ttl'],include_unrestricted_properties=True,max_properties=None,max_classes=None,pick='candidates')
    Adapter=make_adapter(Strategy,shared,api_key)
    def make():
        return Adapter(copy.copy(llmc),params=Params(max_llm_calls=10,enable_web=True,enable_wikidata=True,enable_gap_critic=True,enable_verifier=SETTING['verifier'],kg_max_triples=40,keep_debug=True),subontology_retriever=retriever,linking_method='llm_embedding',ontology_links_by_docid=ctx['linksmap'],kg_triples_by_docid=ctx['kgmap'])
    probe=make()
    kg_hits=sum(bool(ctx['lexical'].retrieve(d)) for _,d in pop) if SETTING['kg']=='lexical' else sum(bool(probe._resolve_doc_kg_triples(d)) for _,d in pop)
    onto_hits=sum(probe._resolve_doc_ontology_links(d) is not None for d in ctx['docs'])
    print(f'{ds}/{NAME}: usable {SETTING["kg"]} KG context={kg_hits}/{len(pop)}; ontology links={onto_hits}/{len(ctx["docs"])}; sample={len(pop)}',flush=True)
    if not a.execute:return None
    common.write(base/'protocol.json',ident)
    lock=threading.Lock()
    def recordpath(i,d):return base/'records'/(rowid(i,d)+'.json')
    def readrecord(i,d):
        r=common.read(recordpath(i,d))
        if r.get('row_hash')!=common.rid(d) or r.get('row_id')!=rowid(i,d) or r.get('variant')!=NAME or r.get('protocol_sha')!=common.sha(ident):
            raise RuntimeError('Record identity mismatch')
        return r
    def work(i,d):
        f=recordpath(i,d)
        if f.exists():return readrecord(i,d)
        s=make();s.rowid=rowid(i,d);s.trace=[];s.diag=Counter();s.usage=Counter();s.labels=s._infer_relation_types_from_doc(d)
        cf=shared/'contexts'/(s.rowid+'.json')
        if cf.exists():s.contexts=common.read(cf)
        else:
            with lock:onto=Strategy._ontology_context(s,d)
            s.contexts={'ontology':onto,'kg':Strategy._kg_context(s,d),'web':Strategy._web_context(s,d),'wikidata':Strategy._wikidata_context(s,d)}
            common.write(cf,s.contexts)
        if SETTING['kg']=='lexical':
            triples=ctx['lexical'].retrieve(d)
            s.contexts['kg']='### KG triples (lexical candidates, not verified entity identities)\n'+'\n'.join(f'- {h} | {r} | {t}' for h,r,t in triples) if triples else '(no kg triples found)'
        dd=copy.deepcopy(d);pred=s.predict_relations(dd,relation_types=s.labels,few_shots=ctx['shots'])
        result=dict(row_hash=common.rid(d),row_id=s.rowid,document_id=common.did(d),variant=NAME,protocol_sha=common.sha(ident),pred_relations=pred,diagnostics=dict(s.diag),usage=dict(s.usage),trace=s.trace,debug=dd.get('_debug',{}))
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
    held=[(d,r) for d,r in zip(docs,records) if common.did(d) not in ctx['tune_ids'] | ctx['demo_ids']]
    held_clean=[(d,r) for d,r in held if common.did(d) not in ctx['source_ids']]
    m['excluding_tune_and_demo_ids']=common.metrics([d for d,_ in held],[r for _,r in held],Aggregator) if held else None
    m['excluding_tune_demo_kg_source_ids']=common.metrics([d for d,_ in held_clean],[r for _,r in held_clean],Aggregator) if held_clean else None
    m['kg_source_overlap']=sum(common.did(d) in ctx['source_ids'] for d in docs)
    m['demo_overlap']=sum(common.did(d) in ctx['demo_ids'] for d in docs)
    m['historical_f1']=ctx['historical'];m['final_settings']=SETTING;m['usable_kg_context_docs']=kg_hits;m['ontology_link_docs']=onto_hits
    byrole={role:dict(calls=0,truncated=0,empty=0) for role in ROLES};providers=Counter()
    for r in records:
        for t in r['trace']:
            role=t['role'];x=byrole[role];x['calls']+=1;x['truncated']+=t.get('finish_reason')=='length';x['empty']+=not bool(t.get('raw_answer','').strip());providers[t.get('provider') or 'not logged']+=1
    m['agent_call_diagnostics']=byrole;m['provider_counts']=dict(providers)
    target=base/a.stage;target.mkdir(parents=True,exist_ok=True);predfile=target/'predictions.jsonl';tmp=predfile.with_suffix('.tmp')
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
    global NAME,SETTING
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',default='all');p.add_argument('--stage',choices=['tune','final'],default='tune')
    p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.workers<1 or a.batch<1:p.error('workers/batch must be positive')
    ds=list(SPECS) if a.datasets=='all' else list(dict.fromkeys(x.strip() for x in a.datasets.split(',') if x.strip()))
    if not ds or any(x not in SPECS for x in ds):p.error('Unknown dataset; choose '+', '.join(SPECS))
    repo=Path.cwd();archive=common.verify();lockhash=verify_locked_config(repo)
    import yaml
    from ragtree.processing.rag.strategies.marag_relations import MARagRelationStrategy,MARAGParams,StateGraph
    from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    from ragtree.evaluation.relations.runner import evaluate_relations
    from ragtree.kg.local_graphstore import LocalGraphStore
    if StateGraph is None:raise RuntimeError('Install langgraph in existing venv before MARAG')
    launcher=load_module('bounded_original_marag_launcher',common.ARCH/'scripts/run_marag_relations.py');builder=load_module('bounded_original_kg_builder',common.ARCH/'scripts/build_kg_from_preprocessed.py')
    cfg=yaml.safe_load((common.ARCH/'configs/default.yaml').read_text());llmc,_=launcher._build_llm_config(cfg,llm_section='marag',backend_override='openrouter',model_override=common.MODEL)
    if cfg['llm']['marag']['backends']['vllm']['max_tokens']!=1024:raise RuntimeError('Original vLLM cap changed')
    contexts=[prepare(repo,d,cfg,launcher,builder,LocalGraphStore,archive,lockhash) for d in ds]
    dry=argparse.Namespace(stage=a.stage,workers=a.workers,batch=a.batch,execute=False)
    root=repo/'results/kbs_provider_ab/marag_bounded_dataset_tuning_v1'
    plans=[]
    for c in contexts:
        base=c['base'];ds=c['ds'];lock=base/'selected.json';prot=base/'protocol.json'
        if a.stage=='final':
            if not lock.exists() or not prot.exists():raise RuntimeError(ds+': finish tune first')
            saved=common.read(lock)
            if saved['protocol_sha']!=common.sha(c['ident']) or saved['winner'] not in CANDIDATES[ds] or saved['setting']!=CANDIDATES[ds][saved['winner']]:raise RuntimeError('Selection mismatch')
            variants=[saved['winner']]
        else:variants=list(CANDIDATES[ds])
        print(ds, 'TUNE',len(c['tune']), 'source/demo-excluded rows; variants',variants,flush=True)
        for NAME in variants:
            SETTING=CANDIDATES[ds][NAME]
            run(c,dry,MARagRelationStrategy,MARAGParams,SubOntologyRetriever,RelationEvalAggregator,evaluate_relations,llmc,None)
        plans.append((c,variants))
    print('PREFLIGHT ALL PASS; no existing DocRED or transfer results modified.',flush=True)
    if not a.execute:return
    key=os.environ.get('OPENROUTER_API_KEY')
    if not key:raise RuntimeError('OPENROUTER_API_KEY missing')
    summary=root/('summary_'+a.stage+'.json');reports=common.read(summary) if summary.exists() else {}
    for c,variants in plans:
        ds=c['ds'];base=c['base'];common.write(base/'protocol.json',c['ident'])
        result={}
        for NAME in variants:
            SETTING=CANDIDATES[ds][NAME]
            result[NAME]=run(c,a,MARagRelationStrategy,MARAGParams,SubOntologyRetriever,RelationEvalAggregator,evaluate_relations,llmc,key)
        if a.stage=='tune':
            # Select once by micro-F1 on the same fixed 40 documents, never using final scores.
            ranking=sorted(result,key=lambda k:(-result[k]['f1'],k));winner=ranking[0]
            selection=dict(winner=winner,setting=CANDIDATES[ds][winner],tuning_n=TUNE_N,protocol_sha=common.sha(c['ident']),ranking=[(k,result[k]['f1']) for k in ranking])
            path=base/'selected.json'
            if path.exists() and common.canon(common.read(path))!=common.canon(selection):raise RuntimeError('Existing winner cannot be changed')
            common.write(path,selection);print('WINNER LOCKED:',ds,selection,flush=True)
        else:
            print('FINAL:',ds,NAME,'all',result[NAME]['f1'],'excluding tune/demo',result[NAME]['excluding_tune_and_demo_ids']['f1'],flush=True)
        reports[ds]=result;common.write(summary,reports)
    print('SUMMARY:',summary,flush=True)

if __name__=='__main__':main()
