"""Offline synthetic integration test. LangGraph is replaced by a linear graph stub only here."""
import argparse, copy, json, os, sys, tempfile, types
from pathlib import Path
from collections import Counter
import kbs_original_agentic_3shot_openrouter as a
# Real dependency not installed in the artifact build container. Test original nodes/edges.
class StateGraph:
    def __init__(self,*_):self.nodes={};self.edges={}
    def add_node(self,n,f):self.nodes[n]=f
    def set_entry_point(self,n):self.entry=n
    def add_edge(self,n,m):self.edges[n]=m
    def compile(self):return self
    def invoke(self,state):
        n=self.entry;seen=[]
        while n!='END':
            assert n not in seen;seen.append(n);state=self.nodes[n](state);n=self.edges[n]
        assert seen==['prepare','plan','web','wikidata','extract','normalize'];return state
mod=types.ModuleType('langgraph');gm=types.ModuleType('langgraph.graph');gm.StateGraph=StateGraph;gm.END='END';sys.modules['langgraph']=mod;sys.modules['langgraph.graph']=gm
archive=a.verify()
from ragtree.processing.orchestrators import relations_runner as runner
from ragtree.kg.local_graphstore import LocalGraphStore
from ragtree.evaluation.relations.metrics import RelationEvalAggregator
from ragtree.evaluation.relations.runner import evaluate_relations
from ragtree.processing.rag.strategies.langgraph_agentic_simple_relations import LangGraphAgenticSimpleRelationStrategy
import yaml
cfg=yaml.safe_load((a.ARCH/'configs/default.yaml').read_text());hybrid=a.load_module('test_hybrid',a.ARCH/'scripts/run_agentic_hybrid_relations.py');builder=a.load_module('test_kg',a.ARCH/'scripts/build_kg_from_preprocessed.py')
# Stub external data only, leave original prompt, graph nodes, parser and scoring unchanged.
def tool(self,d):return '[test] synthetic retrieval'
LangGraphAgenticSimpleRelationStrategy._tool_web_context=tool;LangGraphAgenticSimpleRelationStrategy._tool_wikidata_context=tool
calls=Counter()
def fake(body,key):
    assert body['model']==a.MODEL and body['temperature']==0.0 and 'max_tokens' not in body and 'reasoning' not in body
    assert body['provider']==a.PROVIDER
    prompt=body['messages'][1]['content'];assert prompt.count('Gold relations (JSON)')==3
    ds='docred' if 'P1 : synthetic relation' in prompt else 'other'
    rel='P1 : synthetic relation' if ds=='docred' else 'CAUSE'
    calls['api']+=1
    return {'model':a.MODEL,'provider':'offline-test','choices':[{'finish_reason':'stop','message':{'content':json.dumps({rel:[['E1','E2']], 'unknown':[['E1','E2']]})}}],'usage':{'prompt_tokens':200,'completion_tokens':20,'total_tokens':220,'cost':0.001}},[{'attempt':1,'seconds':0.01,'status':'ok'}]
a.post=fake
with tempfile.TemporaryDirectory() as td:
    os.chdir(td);repo=Path.cwd();root=repo/'results/test';source_specs=copy.deepcopy(a.SPECS)
    a.write(repo/cfg['datasets']['raw']['DocRED']/'rel_info.json',{'P1':'synthetic relation','P2':'other relation'})
    for ds,(_,typ,onto,kgtype,limit,*rest) in source_specs.items():
        # For ESL preserve repeated document IDs to exercise row-index checkpointing.
        rel='P1 : synthetic relation' if ds=='docred_causal' else 'CAUSE'
        d=lambda i,t:{'document_id':f'{ds}-{0 if i==1 else i}','type':t,'title':f'Title {i}','sentences':['An event causes another.'],'entities':{'E1':{'type':'EVENT','mentions':[{'text':'first','sent_id':0}]},'E2':{'type':'EVENT','mentions':[{'text':'second','sent_id':0}]}},'relations':{rel:[['E1','E2']]}}
        docs=[d(i,kgtype) for i in range(3)]+[d(i,typ if typ!='all' else 'test') for i in range(3,7)]
        expected=4 if typ!='all' else 7
        a.SPECS[ds]=(expected,typ,onto,kgtype,limit,*rest)
        dp=repo/cfg['datasets']['preprocessed'][ds];dp.parent.mkdir(parents=True,exist_ok=True);dp.write_text('\n'.join(json.dumps(x) for x in docs)+'\n')
        lp=repo/f'data/preprocessed/{ds}_olink_llm_embedding_onto_{onto}.jsonl';lp.write_text('\n'.join(json.dumps(dict(document_id=a.did(x),ontology_links={})) for x in docs)+'\n')
        ttl=repo/cfg['ontology'][onto];ttl.parent.mkdir(parents=True,exist_ok=True);ttl.write_text('@prefix owl: <http://www.w3.org/2002/07/owl#> .\n<http://example.org/Event> a owl:Class .\n')
        g=LocalGraphStore();n=nt=0
        for doc in builder._iter_docs(dp,doc_types=[kgtype],skip=0,limit=limit):
            n+=1
            for eid,ent in doc['entities'].items():g.upsert_node(eid,{'type':ent.get('type'),'mentions':ent.get('mentions',[])})
            for h,r,t,m in builder._extract_triples_from_doc(doc):g.add_edge(h,r,t,m);nt+=1
        a.write(repo/f'data/kg/{ds}__types={kgtype}_skip=0_limit={limit}__kg.json',{'dataset_key':ds,'params':{'doc_types':kgtype,'skip':0,'limit':limit},'stats':{'num_docs':n,'num_triples':nt,'num_nodes':len(g._nodes),'num_edges':len(g._edges)},'graph':g.to_dict()})
    contexts=[a.prepare(repo,ds,list(a.METHODS),cfg,runner,hybrid,builder,LocalGraphStore,archive,root) for ds in a.SPECS]
    dry=argparse.Namespace(sample='2',workers=12,batch=48,execute=False)
    for ctx in contexts:
        for meth in a.METHODS:a.run(ctx,meth,dry,root/ctx['ds']/meth,None,runner,RelationEvalAggregator,evaluate_relations)
    assert calls['api']==0
    pilot=argparse.Namespace(sample='2',workers=12,batch=48,execute=True)
    full=argparse.Namespace(sample='all',workers=12,batch=48,execute=True)
    for ctx in contexts:
        for meth in a.METHODS:
            base=root/ctx['ds']/meth
            m=a.run(ctx,meth,pilot,base,'fake',runner,RelationEvalAggregator,evaluate_relations);assert m['official']['micro']['f1']==1
            n=calls['api'];m=a.run(ctx,meth,full,base,'fake',runner,RelationEvalAggregator,evaluate_relations);assert m['official']['micro']['f1']==1 and calls['api']-n==len(ctx['pop'])-2
            n=calls['api'];m=a.run(ctx,meth,full,base,'fake',runner,RelationEvalAggregator,evaluate_relations);assert calls['api']==n
            assert m['official']['counts']['num_docs_eval']==len(ctx['pop']);assert m['diagnostics']['llm_calls']==len(ctx['pop'])
    assert calls['api']==2*sum(len(c['pop']) for c in contexts)
    print('PASS: all 10 synthetic method/dataset cells; dry-run, pilot-to-full cache, complete resume, identical evaluator counts, 3 original demonstrations, repeated IDs and DocRED full schema; total simulated API calls',calls['api'])
    # Retry via request/response checkpoint: delete a record, use cached response.
    ctx=contexts[0];meth='arag';base=root/ctx['ds']/meth;rp=next((base/'rows').glob('*/record.json'));rp.unlink();n=calls['api'];a.run(ctx,meth,full,base,'fake',runner,RelationEvalAggregator,evaluate_relations);assert calls['api']==n
    print('PASS: request/response checkpoint resumes without repeat API call')
