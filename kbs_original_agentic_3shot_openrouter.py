#!/usr/bin/env python3
"""Original ARAG and SimpleAgenticRAG, notebook parity, parallel OpenRouter transport."""
from __future__ import annotations
import argparse, copy, dataclasses, hashlib, http.client, importlib.util, json, os, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import error, request

ROOT = Path(__file__).resolve().parent
ARCH = ROOT / 'kbs_agentic_original'
MODEL = 'openai/gpt-oss-20b'
PROVIDER = {'order': ['coreweave', 'deepinfra'], 'allow_fallbacks': True}
# notebook cells: ARAG, SimpleAgenticRAG. Historical F1 from manuscript Table 10.
SPECS = {
    'eventstoryline': (443, 'all', 'owltime', 'full', 10, 22, 25, 7.45, 7.36),
    'fincausal': (967, 'all', 'fibocoreplus', 'train.csv', None, 31, 34, 97.09, 97.70),
    'docred_causal': (998, 'dev', 'docredontology', 'train_annotated', None, 10, 7, 25.77, 24.58),
    'causalbank': (1080, 'all', 'wordnetfull', 'resulted_from', None, 49, 52, 41.37, 49.17),
    'maven_ere': (3516, 'all', 'EventKG', 'train', None, 40, 43, 6.44, 6.31),
}
METHODS = {'simple': 'langgraph_agentic_simple', 'arag': 'agentic_hybrid'}

def canon(x): return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
def digest(x): return hashlib.sha256(x if isinstance(x, bytes) else canon(x).encode()).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def write(p, obj):
    p=Path(p);p.parent.mkdir(parents=True, exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf8');os.replace(t,p)
def rows(p):
    with Path(p).open(encoding='utf8') as f: return [json.loads(s) for s in f if s.strip()]
def did(d): return str(d.get('document_id') or d.get('id') or '')
def load_module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def verify():
    mf=read(ARCH/'SHA256_MANIFEST.json')['files']
    for p,h in mf.items():
        if filehash(ARCH/p)!=h: raise RuntimeError('Archived source mismatch: '+p)
    sys.path.insert(0,str(ARCH))
    import ragtree
    if not Path(ragtree.__file__).resolve().is_relative_to(ARCH): raise RuntimeError('Installed source imported instead of archive')
    print(f'ORIGINAL SOURCE VERIFIED: {len(mf)} files',flush=True)
    return digest(mf)

def request_body(messages):
    # Archived BaseRelationStrategy calls chat(messages) with no kwargs.
    # vLLM client therefore never transmitted YAML max_tokens; keep cap omitted.
    # Explicit temperature=0 matches previous (*) provider campaigns.
    return {'model':MODEL,'messages':messages,'temperature':0.0,'provider':copy.deepcopy(PROVIDER)}

def post(body, key):
    attempts=[]
    for i in range(5):
        req=request.Request('https://openrouter.ai/api/v1/chat/completions', data=canon(body).encode(), method='POST', headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','X-Title':'RAGTree original agentic 3-shot'})
        started=time.monotonic()
        try:
            with request.urlopen(req,timeout=300) as resp: data=json.load(resp)
            if not data.get('choices') or data['choices'][0].get('error') or data.get('error'):
                raise RuntimeError('API returned no successful choice: '+str(data)[:500])
            attempts.append({'attempt':i+1,'seconds':time.monotonic()-started,'status':'ok'})
            return data,attempts
        except error.HTTPError as e:
            if e.code not in (408,429,500,502,503,504) or i==4: raise RuntimeError(f'HTTP {e.code}: {e.read(700)!r}') from e
            attempts.append({'attempt':i+1,'seconds':time.monotonic()-started,'status':e.code})
        except (OSError,http.client.IncompleteRead,TimeoutError,json.JSONDecodeError) as e:
            if i==4: raise
            attempts.append({'attempt':i+1,'seconds':time.monotonic()-started,'status':type(e).__name__})
        time.sleep(min(30,2**(i+1)))
    raise RuntimeError('retry loop exhausted')

def check_kg(path,data,ds,typ,limit,builder,Graph):
    payload=read(path)
    if payload.get('dataset_key')!=ds or payload.get('params')!=dict(doc_types=typ,skip=0,limit=limit): raise RuntimeError(f'{ds}: unexpected KG metadata')
    graph=Graph();source=set();n=nt=0
    for d in builder._iter_docs(data,doc_types=[typ],skip=0,limit=limit):
        n+=1;source.add(did(d))
        for eid,ent in (d.get('entities') or {}).items():
            if isinstance(eid,str) and isinstance(ent,dict): graph.upsert_node(eid,{'type':ent.get('type'),'mentions':ent.get('mentions',[])})
        for h,r,t,meta in builder._extract_triples_from_doc(d): graph.add_edge(h,r,t,meta);nt+=1
    stats=dict(num_docs=n,num_triples=nt,num_nodes=len(graph._nodes),num_edges=len(graph._edges))
    if not n or payload.get('stats')!=stats or payload.get('graph')!=graph.to_dict(): raise RuntimeError(f'{ds}: KG does not match archived builder')
    return source,stats

def prepare(repo,ds,methods,cfg,runner,hybrid,builder,Graph,archive_hash,results_root):
    expected,typ,onto,kgtype,limit,acell,scell,ahist,shist=SPECS[ds]
    data=repo/cfg['datasets']['preprocessed'][ds]
    docs=rows(data);pop=[(i,d) for i,d in enumerate(docs) if runner._doc_type_matches(d,typ)]
    if len(pop)!=expected: raise RuntimeError(f'{ds}: expected {expected} {typ} rows, got {len(pop)}')
    if any(not did(d) or not isinstance(d.get('relations'),dict) for _,d in pop): raise RuntimeError(f'{ds}: malformed evaluation row')
    # Identical first-three collector in both original launchers: all, skip=0, no limit.
    shots=hybrid._collect_few_shots(data,shot_doc_types='all',shot_num=3,shot_skip=0,shot_limit=None)
    if len(shots)!=3: raise RuntimeError(f'{ds}: fewer than three labelled rows')
    demos={did(d) for d in shots}
    relinfo=None; artifacts={str(data.relative_to(repo)):filehash(data)}
    if ds=='docred_causal':
        # Fail explicitly instead of silently taking the historical optional fallback.
        relinfo=runner._load_docred_rel_info(cfg)
        if not isinstance(relinfo,dict) or not relinfo: raise RuntimeError('Missing DocRED relation schema')
        rp=next(Path(v) for k,v in cfg['datasets']['raw'].items() if k.lower()=='docred')/'rel_info.json'
        artifacts[str(rp)]=filehash(rp)
    llmc=runner._build_llm_config_from_yaml(cfg=cfg,sections=runner.RunnerLLMSections(llm_section='agentic_hybrid',prompt_section='agentic_hybrid',system_prompt_key='agentic_hybrid_docre'),backend_override='vllm',model_override=None)
    if llmc.model!=MODEL: raise RuntimeError('Unexpected historical model')
    # agentic_simple section absent, original simple launcher falls back to this same config.
    if 'agentic_simple' in cfg['llm']: raise RuntimeError('Unexpected archive configuration')
    cfgllm=dataclasses.asdict(llmc);llmc.backend='openrouter'
    source=set();kgmap={};linksmap={};ttl=None;stats=None;hybrid_artifacts={}
    if 'arag' in methods:
        links=repo/f'data/preprocessed/{ds}_olink_llm_embedding_onto_{onto}.jsonl'
        kg=repo/f'data/kg/{ds}__types={kgtype}_skip=0_limit={limit}__kg.json'
        ttl=repo/cfg['ontology'][onto]
        for p in (links,kg,ttl):
            if not p.is_file(): raise RuntimeError('Missing historical artifact: '+str(p))
            hybrid_artifacts[str(p.relative_to(repo))]=filehash(p)
        source,stats=check_kg(kg,data,ds,kgtype,limit,builder,Graph)
        linksmap=hybrid._load_jsonl_doc_map(links,'ontology_links');kgmap=hybrid._load_kg_doc_triples(kg)
    ctx=dict(ds=ds,docs=docs,pop=pop,typ=typ,data=data,onto=onto,ttl=ttl,shots=shots,demos=demos,source=source,stats=stats,linksmap=linksmap,kgmap=kgmap,relinfo=relinfo,llmc=llmc,ident={})
    for meth in methods:
        params=parameters(meth)
        ident=dict(dataset=ds,method=METHODS[meth],notebook_cell=acell if meth=='arag' else scell,archive_sha=archive_hash,runner_sha=filehash(__file__),artifacts={**artifacts,**(hybrid_artifacts if meth=='arag' else {})},population=expected,doc_type=typ,shots=[{'id':did(d),'row_sha':digest(d)} for d in shots],shot_doc_types='all',params=dataclasses.asdict(params),historical_llm_config=cfgllm,transport={'model':MODEL,'temperature':0.0,'provider':PROVIDER,'max_tokens':'omitted (original client did not forward YAML cap)'},schema='original launcher schema; full DocRED augmented labels; other datasets per-document gold keys or fallback',normalization='original strategy strict; no aliases',retriever={'max_properties':120,'max_classes':200,'pick':'candidates','include_unrestricted_properties':True} if meth=='arag' else None)
        base=results_root/ds/meth;old=base/'protocol.json'
        if old.exists() and read(old)!=ident: raise RuntimeError(f'{ds}/{meth}: checkpoint protocol mismatch; no overwrite')
        ctx['ident'][meth]=ident
    print(f'{ds}: {len(pop)} rows ({typ}); 3 shot rows, {len(demos)} distinct IDs: {[did(d) for d in shots]}',flush=True)
    if 'arag' in methods:
        print(f'  ARAG ontology={onto}, linked rows={sum(d.get("ontology_links") is not None or did(d) in linksmap for _,d in pop)}/{len(pop)}; KG verified={stats}; usable KG rows={sum(bool(kgmap.get(did(d))) for _,d in pop)}/{len(pop)}; KG-source overlap={sum(did(d) in source for _,d in pop)}',flush=True)
    return ctx

def parameters(meth):
    if meth=='arag':
        from ragtree.processing.rag.strategies.agentic_hybrid_relations import AgenticHybridParams
        return AgenticHybridParams(max_llm_calls=1,kg_max_triples=40,include_ontology_structured=True,include_ontology_ttl=False,max_sentences_in_prompt=None)
    from ragtree.processing.rag.strategies.langgraph_agentic_simple_relations import LangGraphAgenticSimpleParams
    return LangGraphAgenticSimpleParams(max_llm_calls=2,planner_mode='rule',planner_depth=1,planner_verbosity='minimal',enable_web=True,enable_wikidata=True,web_timeout_sec=3.0,wikidata_timeout_sec=3.0,web_max_chars=1500,wikidata_max_chars=1500,web_top_k=2,wikidata_top_k=2,max_sentences_in_prompt=None)

def make_factory(ctx,meth,base,key):
    from ragtree.processing.rag.strategies.agentic_hybrid_relations import AgenticHybridRelationStrategy
    from ragtree.processing.rag.strategies.langgraph_agentic_simple_relations import LangGraphAgenticSimpleRelationStrategy
    from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
    Strategy=AgenticHybridRelationStrategy if meth=='arag' else LangGraphAgenticSimpleRelationStrategy
    retriever=None;ontolock=threading.Lock();webcache={};wikicache={};tool_locks={};tool_guard=threading.Lock()
    if meth=='arag':
        retriever=SubOntologyRetriever(ontology_key=ctx['onto'],ttl_path=ctx['ttl'].relative_to(Path.cwd()),include_unrestricted_properties=True,max_properties=120,max_classes=200,pick='candidates')
        _=retriever.graph  # parse once, before parallel workers
    class Adapter(Strategy):
        def _init_llm_client(self): return None
        def _saved_context(self,name,fn):
            p=self.rowdir/(name+'.json')
            if p.exists():
                saved=read(p)
                if saved.get('protocol_sha')!=self.protocol or saved.get('row_sha')!=self.row_sha:raise RuntimeError('Context identity mismatch')
                value=saved['value']
            else:
                value=fn();write(p,{'value':value,'protocol_sha':self.protocol,'row_sha':self.row_sha})
            self.contexts[name]={'chars':len(value),'nonempty':bool(value) and not value.startswith('(no ')}
            return value
        def _ontology_context_block(self,d):
            def build():
                with ontolock: return Strategy._ontology_context_block(self,d)
            return self._saved_context('ontology',build)
        def _kg_context_block(self,d,labels): return self._saved_context('kg',lambda:Strategy._kg_context_block(self,d,labels))
        def _tool_context(self,d,name,fn):
            terms='||'.join(self._pick_query_terms(d,max_terms=3))
            with tool_guard: lk=tool_locks.setdefault((name,terms),threading.Lock())
            def build():
                with lk: return fn(d)
            return self._saved_context(name,build)
        def _tool_web_context(self,d): return self._tool_context(d,'web',lambda doc:Strategy._tool_web_context(self,doc))
        def _tool_wikidata_context(self,d): return self._tool_context(d,'wikidata',lambda doc:Strategy._tool_wikidata_context(self,doc))
        def _call_llm(self,messages):
            if self.trace: raise RuntimeError('Unexpected second LLM call; archived topology expected one')
            body=request_body(messages);reqpath=self.rowdir/'request.json';respath=self.rowdir/'response.json'
            if reqpath.exists():
                old=read(reqpath)
                # ontology serialization has a timestamp and unordered sets; the first actual request is authoritative on resume.
                if old.get('protocol_sha')!=self.protocol or old.get('row_sha')!=self.row_sha: raise RuntimeError('Request identity mismatch')
                body=old['body']
            else: write(reqpath,{'protocol_sha':self.protocol,'row_sha':self.row_sha,'body':body})
            h=digest(body)
            if respath.exists():
                stored=read(respath)
                if stored.get('request_sha')!=h: raise RuntimeError('Response identity mismatch')
                data=stored['response'];attempts=stored['attempts']
            else:
                data,attempts=post(body,key);write(respath,{'request_sha':h,'response':data,'attempts':attempts})
            choice=data['choices'][0];msg=choice.get('message') or {};answer=msg.get('content') or ''
            if not isinstance(answer,str): raise RuntimeError('Non-string content; original client expected string')
            self.trace.append(dict(request_sha=h,finish_reason=choice.get('finish_reason'),provider=data.get('provider'),model=data.get('model'),usage=data.get('usage') or {},empty=not bool(answer.strip()),attempts=attempts,seconds=sum(x['seconds'] for x in attempts),raw_answer=answer))
            return answer
        def _extract_json_object(self,text):
            out=Strategy._extract_json_object(self,text);self.parse_ok=isinstance(out,dict);return out
    def make(rowdir,protocol,row_sha):
        kwargs={'params':parameters(meth)}
        if meth=='arag':kwargs.update(retriever=retriever,ontology_key=ctx['onto'],linking_method='llm_embedding')
        s=Adapter(copy.copy(ctx['llmc']),**kwargs)
        if meth=='simple':s._cache_wikipedia=webcache;s._cache_wikidata=wikicache
        s.rowdir=rowdir;s.protocol=protocol;s.row_sha=row_sha;s.contexts={};s.trace=[];s.parse_ok=False
        return s
    return make

def metrics(items,Aggregator):
    ag=Aggregator(ignore_labels={'null'})
    for d,r in items:ag.update(gold_relations=d['relations'],pred_relations=r['pred_relations'])
    return ag.compute_metrics()

def run(ctx,meth,args,base,key,runner,Aggregator,evaluate):
    pop=ctx['pop'] if args.sample=='all' else ctx['pop'][:int(args.sample)]
    ident=ctx['ident'][meth];protocol=digest(ident);make=make_factory(ctx,meth,base,key)
    # Compile actual graph in preflight, without invoking online tools.
    if meth=='simple':make(base/'preflight',protocol,'preflight')._build_graph()
    if not args.execute:return None
    write(base/'protocol.json',ident)
    def rowdir(i,d):return base/'rows'/f'{i:06d}-{digest(d)[:24]}'
    def get(i,d):
        r=read(rowdir(i,d)/'record.json')
        if r.get('protocol_sha')!=protocol or r.get('row_sha')!=digest(d) or r.get('index')!=i:raise RuntimeError('Checkpoint mismatch')
        return r
    def work(i,d):
        rd=rowdir(i,d);rp=rd/'record.json'
        if rp.exists():return get(i,d)
        s=make(rd,protocol,digest(d));doc=copy.deepcopy(d)
        if meth=='arag':
            if 'ontology_links' not in doc and did(doc) in ctx['linksmap']:doc['ontology_links']=ctx['linksmap'][did(doc)]
            doc['_kg_context']={'triples':ctx['kgmap'].get(did(doc),[])}
        labels=runner._determine_relation_types_for_doc(doc,cli_relation_types=None)
        if ctx['relinfo'] is not None:labels=runner._augment_docred_relation_types(labels,ctx['relinfo'])
        t=time.monotonic();pred=s.predict_relations(doc,relation_types=labels,few_shots=ctx['shots'])
        if len(s.trace)!=1 or not isinstance(pred,dict):raise RuntimeError('Unexpected original strategy output/call count')
        r=dict(protocol_sha=protocol,index=i,row_sha=digest(d),document_id=did(d),pred_relations=pred,parse_ok=s.parse_ok,trace=s.trace,contexts=s.contexts,elapsed_seconds=time.monotonic()-t)
        write(rp,r);return r
    pending=[]
    for i,d in pop:
        if (rowdir(i,d)/'record.json').exists():get(i,d)
        else:pending.append((i,d))
    print(f'[{ctx["ds"]}/{meth}] cached={len(pop)-len(pending)} pending={len(pending)}',flush=True)
    start=time.monotonic()
    for pos in range(0,len(pending),args.batch):
        batch=pending[pos:pos+args.batch];errs=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(work,i,d):(i,did(d)) for i,d in batch}
            for f in as_completed(futures):
                try:f.result()
                except Exception as e:errs.append((futures[f],repr(e)))
        print(f'[{ctx["ds"]}/{meth}] saved={len(batch)-len(errs)}/{len(batch)} errors={len(errs)}',flush=True)
        if errs:
            write(base/'last_errors.json',errs);raise RuntimeError('Resume with same command: '+repr(errs[:5]))
    records=[get(i,d) for i,d in pop];items=[(d,r) for (_,d),r in zip(pop,records)]
    target=base/f'eval_{len(pop)}';target.mkdir(parents=True,exist_ok=True);predfile=target/'predictions.jsonl';tmp=predfile.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8') as f:
        for d,r in items:f.write(json.dumps(dict(d,pred_relations=r['pred_relations']),ensure_ascii=False)+'\n')
    os.replace(tmp,predfile)
    official=evaluate(gold_path=ctx['data'],pred_path=predfile,doc_type_filter=ctx['typ'],ignore_labels=['null'])
    direct=metrics(items,Aggregator);c=official['counts']
    if any(c[k]!=direct['counts'][k] for k in ('tp','fp','fn')) or c['num_docs_eval']!=len(pop) or c['num_docs_missing_gold']!=0:raise RuntimeError('Archived evaluator mismatch')
    usage=Counter();providers=Counter();diag=Counter();contexts=Counter();byrow=[]
    for d,r in items:
        tr=r['trace'][0];providers[tr.get('provider') or 'not logged']+=1
        for k,v in tr['usage'].items():
            if k in ('prompt_tokens','completion_tokens','total_tokens','cost') and isinstance(v,(int,float)):usage[k]+=v
        diag['llm_calls']+=1;diag['truncated']+=tr.get('finish_reason')=='length';diag['empty']+=tr['empty'];diag['parse_failed']+=not r['parse_ok'];diag['retry_attempts']+=max(0,len(tr['attempts'])-1);diag['usage_missing']+=not bool(tr['usage']);diag['cost_missing']+='cost' not in tr['usage']
        for name,value in r['contexts'].items():contexts[name+'_chars']+=value['chars'];contexts[name+'_nonempty']+=value['nonempty']
        one=metrics([(d,r)],Aggregator)['counts'];byrow.append(dict(index=r['index'],document_id=r['document_id'],row_sha=r['row_sha'],tp=one['tp'],fp=one['fp'],fn=one['fn'],parse_ok=r['parse_ok'],finish_reason=tr['finish_reason'],usage=tr['usage'],elapsed_seconds=r['elapsed_seconds']))
    excludes=ctx['demos'] | (ctx['source'] if meth=='arag' else set())
    subset=[(d,r) for d,r in items if did(d) not in excludes]
    old=SPECS[ctx['ds']][7 if meth=='arag' else 8];m=dict(dataset=ctx['ds'],method=METHODS[meth],n_docs=len(pop),population=len(ctx['pop']),historical_f1_percent=old,protocol_sha=protocol,official=official,excluding_demo_and_kg_source_ids={'n_docs':len(subset),'metrics':metrics(subset,Aggregator)} if subset else None,demo_overlap=sum(did(d) in ctx['demos'] for d,_ in items),kg_source_overlap=sum(did(d) in ctx['source'] for d,_ in items) if meth=='arag' else 0,usable_kg_rows=sum(bool(ctx['kgmap'].get(did(d))) for d,_ in items) if meth=='arag' else None,usage=dict(usage),provider_counts=dict(providers),diagnostics=dict(diag),context_counts=dict(contexts),wall_seconds_this_invocation=time.monotonic()-start,recorded_document_seconds=sum(r['elapsed_seconds'] for r in records))
    write(target/'per_document.json',byrow);write(target/'metrics.json',m)
    micro=official['micro'];print(f'=== FINISHED {ctx["ds"]}/{meth}: {len(pop)}/{len(ctx["pop"])} MICRO-F1={100*micro["f1"]:.4f}% P={100*micro["precision"]:.4f}% R={100*micro["recall"]:.4f}% TP={c["tp"]} FP={c["fp"]} FN={c["fn"]} ===',flush=True)
    print('  usage:',canon(m['usage']),'diagnostics:',canon(m['diagnostics']),'providers:',canon(m['provider_counts']),'report:',target/'metrics.json',flush=True)
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--methods',default='all');p.add_argument('--datasets',default='all');p.add_argument('--sample',default='20');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--execute',action='store_true');a=p.parse_args()
    methods=list(METHODS) if a.methods=='all' else list(dict.fromkeys(x.strip() for x in a.methods.split(',')))
    datasets=list(SPECS) if a.datasets=='all' else list(dict.fromkeys(x.strip() for x in a.datasets.split(',')))
    if not methods or any(x not in METHODS for x in methods):p.error('methods: all, simple, arag, or comma-separated')
    if not datasets or any(x not in SPECS for x in datasets):p.error('datasets: '+', '.join(SPECS))
    if a.workers<1 or a.batch<1:p.error('workers/batch must be positive')
    if a.sample!='all':
        try:n=int(a.sample)
        except ValueError:p.error('sample must be a positive integer or all')
        if not 1<=n<=min(SPECS[d][0] for d in datasets):p.error('sample outside dataset size')
    repo=Path.cwd();archive=verify();root=repo/'results/kbs_provider_ab/original_agentic_3shot_v1'
    import yaml, fcntl
    from ragtree.processing.orchestrators import relations_runner as runner
    from ragtree.kg.local_graphstore import LocalGraphStore
    from ragtree.ontologies.retrieval.subontology import OntologyGraphCache
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    from ragtree.evaluation.relations.runner import evaluate_relations
    cfg=yaml.safe_load((ARCH/'configs/default.yaml').read_text(encoding='utf8'))
    hybrid=load_module('archived_agentic_hybrid_launcher',ARCH/'scripts/run_agentic_hybrid_relations.py');builder=load_module('archived_agentic_kg_builder',ARCH/'scripts/build_kg_from_preprocessed.py')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.campaign.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another agentic campaign is running')
        ctxs=[prepare(repo,d,methods,cfg,runner,hybrid,builder,LocalGraphStore,archive,root) for d in datasets]
        dry=copy.copy(a);dry.execute=False
        for meth in methods:
            for ctx in ctxs:
                run(ctx,meth,dry,root/ctx['ds']/meth,None,runner,RelationEvalAggregator,evaluate_relations)
                OntologyGraphCache._cache.clear()
        print('PREFLIGHT ALL PASS: '+str(len(ctxs)*len(methods))+' experiments. No existing results changed.',flush=True)
        if not a.execute:return
        key=os.getenv('OPENROUTER_API_KEY')
        if not key:raise RuntimeError('OPENROUTER_API_KEY not set')
        summary=root/('summary_all_completed.json' if a.sample=='all' else f'summary_sample_{int(a.sample)}_completed.json');reports=read(summary) if summary.exists() else {}
        for meth in methods:
            for ctx in ctxs:
                m=run(ctx,meth,a,root/ctx['ds']/meth,key,runner,RelationEvalAggregator,evaluate_relations);reports[f'{ctx["ds"]}/{meth}']=m;write(summary,reports)
                OntologyGraphCache._cache.clear()
        print(f'ALL REQUESTED EXPERIMENTS COMPLETE: {len(ctxs)*len(methods)}; cumulative summary entries={len(reports)}; {summary}',flush=True)

if __name__=='__main__':main()
