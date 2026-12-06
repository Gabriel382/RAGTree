#!/usr/bin/env python3
"""Local-only 2x2 CausalBank MARAG diagnostic, using frozen original Gemma contexts.
Derived from kbs_gemma_marag_hybrid.py and the verified historical adapter.
Never writes historical records. Runs only the original 40 tuning rows.
"""
from __future__ import annotations
import argparse, copy, fcntl, hashlib, json, os, subprocess, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import request, error

REPO=Path(__file__).resolve().parent
ROOT=REPO/'results/kbs_gemma_local_v1/marag_reasoning_diagnostic_v1'
OLD=REPO/'results/kbs_gemma_local_v1/marag_hybrid_v1/out4096/causalbank'
GPT=REPO/'results/kbs_provider_ab/marag_causalbank_maven_diagnostic_v2/causalbank/dense_complete_shots'
LOCAL='RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic'
BASE='http://127.0.0.1:8001'
MAX_CONTEXT=32768
CONDITIONS={'A_off_4k':(False,4096),'B_on_4k':(True,4096),'C_off_16k':(False,16384),'D_on_16k':(True,16384)}
HASHES={
 'kbs_marag_docred_tune_final.py':'33e8ee260da9132ed0ebd08dd9ff7a15a384f91d046548afc749462ce5995eea',
 'kbs_marag_dataset_specific_bounded.py':'e6c5918880254fb7b7c30916363870a6272f4dd359d5f5bc9de2599aaa6b5356',
 'kbs_marag_causalbank_maven_diagnostic.py':'f333a2d2b1cfaed0f11923710a8f8af663a4112182f9a7899e92a164b79bd4a2',
 'kbs_marag_remaining_optimized.py':'00e55cb634c6531cc7903bc334aec227105a72f2f2335bed80c2414be82b4531',
 'kbs_gemma_marag_hybrid.py':'f87c88aed50e45b6841b46d8cf9f6829abe043ebbad528b07288bf5870f37dae',
}

def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)
def lock(path):
 path.parent.mkdir(parents=True,exist_ok=True);f=path.open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f

def verify_sources():
 for name,h in HASHES.items():
  p=REPO/name
  if not p.is_file() or sha(p.read_bytes())!=h:raise RuntimeError('Historical launcher missing or changed: '+name)

class NoRedirect(request.HTTPRedirectHandler):
 def redirect_request(self,*a,**kw):raise RuntimeError('Unexpected HTTP redirect')
OPENER=request.build_opener(request.ProxyHandler({}),NoRedirect())
def http(path,body=None,timeout=900):
 if path not in ('/v1/models','/tokenize','/v1/chat/completions'):raise RuntimeError('Only local vLLM endpoints are permitted')
 r=request.Request(BASE+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer local-only'})
 with OPENER.open(r,timeout=timeout) as f:return json.load(f)

def tokenize(messages,thinking):
 data=http('/tokenize',dict(model=LOCAL,messages=messages,add_generation_prompt=True,chat_template_kwargs={'enable_thinking':thinking}),timeout=60)
 n=data.get('count');tokens=data.get('tokens')
 if not isinstance(n,int) or n<1 or (isinstance(tokens,list) and len(tokens)!=n):raise RuntimeError('Unexpected tokenize response')
 return n,tokens

def model_check(thinking):
 data=http('/v1/models',timeout=15)
 if not any(x.get('id')==LOCAL and x.get('max_model_len')==MAX_CONTEXT for x in data.get('data',[])):raise RuntimeError('Expected local FP8 Gemma model with 32768 context on port 8001')
 messages=[{'role':'user','content':'Explain why 37 times 23 equals 851.'}]
 off=tokenize(messages,False);on=tokenize(messages,True)
 print('TEMPLATE PREFLIGHT: tokens off/on',off[0],on[0],'different',off!=on,flush=True)
 if thinking and off==on:raise RuntimeError('Thinking toggle did not change tokenized template; verify local chat template before running thinking conditions')

def payload(messages,setting,role,thinking,cap):
 wanted=min(cap,setting['caps'][role]);n,_=tokenize(messages,thinking)
 actual=min(wanted,MAX_CONTEXT-n-16)
 if actual<1:raise RuntimeError(f'Prompt exceeds local context: {n} tokens')
 if actual<wanted:print('CONTEXT BUDGET REDUCTION',role,'prompt',n,'requested',wanted,'effective',actual,flush=True)
 return dict(model=LOCAL,messages=messages,temperature=0.0,max_tokens=actual,chat_template_kwargs={'enable_thinking':thinking})

def transport(body,key=None):
 if body.get('model')!=LOCAL:raise RuntimeError('Nonlocal generation blocked')
 for i in range(4):
  try:
   data=http('/v1/chat/completions',body)
   if data.get('model')!=LOCAL or not data.get('choices') or data['choices'][0].get('error') or data['choices'][0].get('finish_reason')=='error':raise RuntimeError('Unexpected local completion')
   usage=data.setdefault('usage',{})
   n=usage.get('prompt_tokens')
   if isinstance(n,int) and n+body['max_tokens']>MAX_CONTEXT:raise RuntimeError('Actual prompt plus output budget exceeds context')
   data['provider']='local-vllm';usage['cost']=0.0
   return data
  except error.HTTPError as e:
   msg=e.read(1500).decode(errors='replace')
   if e.code not in (408,429,500,502,503,504) or i==3:raise RuntimeError(f'Local HTTP {e.code}: {msg[:500]}') from e
  except (TimeoutError,ConnectionError,error.URLError):
   if i==3:raise
  time.sleep(2**(i+1))
 raise RuntimeError('Local retry loop exhausted')


def run(a):
 thinking,cap=CONDITIONS[a.condition]
 verify_sources();model_check(thinking)
 import kbs_marag_docred_tune_final as common
 import kbs_marag_dataset_specific_bounded as prior
 import kbs_marag_causalbank_maven_diagnostic as diag
 archive=common.verify();lockhash=prior.verify_locked_config(REPO)
 import yaml
 from ragtree.processing.rag.strategies.marag_relations import MARagRelationStrategy as Strategy,MARAGParams as Params,StateGraph
 from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever as Retriever
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator as Aggregator
 from ragtree.kg.local_graphstore import LocalGraphStore as Graph
 if StateGraph is None:raise RuntimeError('Install langgraph in postdocvenv')
 ds='causalbank';name='dense_complete_shots'
 launcher=prior.load_module('diagnostic_archived_launcher',common.ARCH/'scripts/run_marag_relations.py')
 builder=prior.load_module('diagnostic_archived_builder',common.ARCH/'scripts/build_kg_from_preprocessed.py')
 cfg=yaml.safe_load((common.ARCH/'configs/default.yaml').read_text())
 llmc,_=launcher._build_llm_config(cfg,llm_section='marag',backend_override='openrouter',model_override=common.MODEL)
 ctx=prior.prepare(REPO,ds,cfg,launcher,builder,Graph,archive,lockhash)
 rank=common.read(REPO/diag.ROOT/ds/'ranking.json')['ranking']
 if rank[0][0]!=name:raise RuntimeError('CausalBank winner mismatch')
 setting=diag.VARIANTS[ds][name]
 if setting['verifier'] or not setting['gap'] or setting['rounds']!=1:raise RuntimeError('Unexpected historical topology')
 prior.NAME=name;prior.SETTING=setting
 pop=ctx['tune']
 if len(pop)!=40 or len(ctx['population'])!=1080 or len(ctx['shots'])!=3:raise RuntimeError('Unexpected cohort or historical data')
 old_ident=read(OLD/'protocol.json');gpt_ident=read(GPT/'protocol.json')
 if old_ident.get('historical_settings')!=setting or old_ident.get('historical_variant')!=name or old_ident.get('historical_identity_sha')!=sha(ctx['ident']):raise RuntimeError('Gemma historical protocol differs')
 if old_ident.get('runner_sha')!=HASHES['kbs_gemma_marag_hybrid.py']:raise RuntimeError('Gemma historical runner differs')
 if gpt_ident.get('setting')!=setting:raise RuntimeError('GPT-OSS historical settings differ')
 frozen={};old_records=[];gpt_records=[]
 for i,d in pop:
  rid=prior.rowid(i,d);p=OLD/'contexts'/(rid+'.json');context=read(p)
  if set(context)!= {'ontology','kg','web','wikidata'}:raise RuntimeError('Unexpected frozen context keys: '+rid)
  frozen[rid]=context
  for root,ident,records in [(OLD,old_ident,old_records),(GPT,gpt_ident,gpt_records)]:
   r=read(root/'records'/(rid+'.json'))
   if r.get('row_hash')!=common.rid(d) or r.get('row_id')!=rid or r.get('protocol_sha')!=sha(ident):raise RuntimeError('Historical record identity mismatch: '+rid+' '+str(root))
   if [t['role'] for t in r['trace']]!=['base','gap']:raise RuntimeError('Historical role mismatch: '+rid)
   if root==OLD and r.get('backend')!='api':raise RuntimeError('Unexpected Gemma cached backend')
   records.append(r)
 base=ROOT/a.condition;guard=lock(base/'.lock')
 identity={'version':1,'condition':a.condition,'dataset':ds,'historical_variant':name,'historical_settings':setting,'archive':archive,'source_hashes':HASHES,'runner_sha':sha(Path(__file__).read_bytes()),'local_model':LOCAL,'local_context':MAX_CONTEXT,'thinking':thinking,'requested_cap':cap,'temperature':0.0,'cohort':[prior.rowid(i,d) for i,d in pop],'frozen_context_sha':sha(frozen),'old_protocol_sha':sha(old_ident),'gpt_protocol_sha':sha(gpt_ident)}
 ip=base/'protocol.json'
 if ip.exists() and read(ip)!=identity:raise RuntimeError('Diagnostic checkpoint mismatch; no overwrite')
 if not ip.exists():write(ip,identity)
 ph=sha(identity)
 common.request_for=lambda messages,s,role:payload(messages,s,role,thinking,cap)
 common.post=lambda body,k:transport(body,k)
 Adapter=diag.make_adapter(Strategy,base/'local',None)
 retriever=Retriever(ontology_key=ctx['onto'],ttl_path=ctx['ttl'],include_unrestricted_properties=True,max_properties=None,max_classes=None,pick='candidates')
 def make():return Adapter(copy.copy(llmc),params=Params(max_llm_calls=10,enable_web=True,enable_wikidata=True,enable_gap_critic=True,enable_verifier=False,kg_max_triples=40,keep_debug=True),subontology_retriever=retriever,linking_method='llm_embedding',ontology_links_by_docid=ctx['linksmap'],kg_triples_by_docid=ctx['kgmap'])
 def rp(i,d):return base/'records'/(prior.rowid(i,d)+'.json')
 def readrec(i,d):
  r=read(rp(i,d))
  if r.get('protocol_sha')!=ph or r.get('row_hash')!=common.rid(d) or r.get('row_id')!=prior.rowid(i,d) or r.get('backend')!='local':raise RuntimeError('Diagnostic record identity mismatch')
  return r
 def work(i,d):
  f=rp(i,d)
  if f.exists():return readrec(i,d)
  s=make();s.rowid=prior.rowid(i,d);s.trace=[];s.diag=Counter();s.usage=Counter();s.labels=s._infer_relation_types_from_doc(d)
  s.contexts=copy.deepcopy(frozen[s.rowid])
  dd=copy.deepcopy(d);pred=s.predict_relations(dd,relation_types=s.labels,few_shots=ctx['shots'])
  if [t['role'] for t in s.trace]!=['base','gap']:raise RuntimeError('Incomplete native agent trace')
  rec=dict(row_hash=common.rid(d),row_id=s.rowid,document_id=common.did(d),protocol_sha=ph,backend='local',variant=name,pred_relations=pred,diagnostics=dict(s.diag),usage=dict(s.usage),trace=s.trace,debug=dd.get('_debug',{}))
  common.write(f,rec);return rec
 def metrics(rows,records):return common.metrics(rows,records,Aggregator)
 def stage_report(rows,records):
  # The same archived parser and normalizer used in the original GPT-OSS stage audit.
  strategy=object.__new__(Strategy);strategy.params=Params(keep_debug=False)
  agg={role:Aggregator(ignore_labels={'null'}) for role in ('base','gap','union','final')}
  stats={role:Counter() for role in ('base','gap')}
  final=Counter()
  for d,r in zip(rows,records):
   labels=strategy._infer_relation_types_from_doc(d);parsed={}
   for t in r['trace']:
    role=t['role'];q=stats[role];raw=str(t.get('decoded_answer',t.get('raw_answer','')) or '')
    obj=strategy._extract_json_object(raw);parsed[role]=diag.normalized(strategy,d,obj,labels,setting['alias'])
    q['calls']+=1;q['visible_chars']+=len(raw);q['native_parse_failed']+=not isinstance(obj,dict);q['raw_pairs']+=len(diag.pairset(obj));q['normalized_pairs']+=len(diag.pairset(parsed[role]));q['truncated']+=t.get('finish_reason')=='length'
    u=t.get('usage') or {};q['completion_tokens']+=u.get('completion_tokens') or 0;q['reported_reasoning_tokens']+=(u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
   union=diag.normalized(strategy,d,(r.get('debug') or {}).get('marag',{}).get('merged_pred_raw'),labels,setting['alias']) if isinstance((r.get('debug') or {}).get('marag',{}).get('merged_pred_raw'),dict) else strategy._merge_prediction_dicts(labels,parsed.get('base',{}),parsed.get('gap',{}))
   for role,p in [('base',parsed.get('base',{})),('gap',parsed.get('gap',{})),('union',union),('final',r['pred_relations'])]:diag.update(agg[role],d,p)
   final['pairs']+=len(diag.pairset(r['pred_relations']));final['empty_docs']+=not bool(diag.pairset(r['pred_relations']))
  return {'stages':{k:{kk:vv for kk,vv in diag.count_summary(v).items() if kk!='per_relation'} for k,v in agg.items()},'raw_by_role':{k:dict(v) for k,v in stats.items()},'final':dict(final)}
 rows=[d for _,d in pop]
 refs={'gptoss_cached':metrics(rows,gpt_records),'gemma_api_cached':metrics(rows,old_records)}
 print('MATCHED CACHED BASELINES (40 docs)',json.dumps({k:{kk:v[kk] for kk in ('f1','precision','recall','tp','fp','fn')} for k,v in refs.items()}),flush=True)
 pending=[(i,d) for i,d in pop if not rp(i,d).is_file()]
 for i,d in pop:
  if rp(i,d).is_file():readrec(i,d)
 print('START',a.condition,'40 docs; pending',len(pending),'thinking',thinking,'cap',cap,'frozen contexts',len(frozen),flush=True)
 try:
  for j in range(0,len(pending),a.batch):
   batch=pending[j:j+a.batch];errs=[]
   with ThreadPoolExecutor(max_workers=a.workers) as pool:
    fs={pool.submit(work,i,d):prior.rowid(i,d) for i,d in batch}
    for f in as_completed(fs):
     try:f.result()
     except Exception as e:errs.append((fs[f],repr(e)))
   print('BATCH',a.condition,'saved',len(batch)-len(errs),'/',len(batch),'errors',len(errs),flush=True)
   if errs:write(base/'last_errors.json',errs);raise RuntimeError('Resume safe: '+repr(errs[:3]))
 finally:
  pairs=[(d,readrec(i,d)) for i,d in pop if rp(i,d).is_file()]
  matched=[d for d,_ in pairs];rr=[r for _,r in pairs]
  status={'condition':a.condition,'expected':40,'completed':len(rr),'reference_metrics_40':refs,'metrics':metrics(matched,rr) if rr else None}
  budgets=Counter();reason=Counter()
  for f in (base/'local'/'calls').glob('*/*.json'):
   x=read(f);body=x['request'];res=x['response'];c=res['choices'][0];msg=c.get('message') or {};u=res.get('usage') or {}
   budgets[str(body['max_tokens'])]+=1;reason['calls']+=1;reason['reasoning_field_nonempty']+=bool(msg.get('reasoning_content') or msg.get('reasoning'));reason['reasoning_field_characters']+=len(str(msg.get('reasoning_content') or msg.get('reasoning') or ''));reason['reported_reasoning_tokens']+=(u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
  status['effective_cap_counts']=dict(budgets);status['reasoning_response_diagnostics']=dict(reason)
  write(base/'status.json',status)
  if len(rr)==40:
   status['stage_audit']={ 'local':stage_report(rows,rr),'gptoss_cached':stage_report(rows,gpt_records),'gemma_api_cached':stage_report(rows,old_records)}
   write(base/'status.json',status)
  print('STATUS',a.condition,len(rr),'/40',json.dumps(status['metrics']),flush=True)
  print('CAPS',dict(budgets),'REASONING',dict(reason),flush=True)
  if 'stage_audit' in status:print('STAGES',json.dumps(status['stage_audit']),flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--condition',choices=['all',*CONDITIONS],default='all');p.add_argument('--workers',type=int,default=4);p.add_argument('--batch',type=int,default=8);a=p.parse_args()
 if min(a.workers,a.batch)<1:p.error('Positive workers and batch required')
 if Path.cwd()!=REPO:raise RuntimeError('Run from repository root')
 if a.condition!='all':run(a);return
 guard=lock(ROOT/'.campaign.lock')
 for c in CONDITIONS:
  cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--condition',c,'--workers',str(a.workers),'--batch',str(a.batch)]
  subprocess.run(cmd,check=True)
 print('\nFINAL MATCHED COHORT (40 docs each):',flush=True)
 for c in CONDITIONS:
  r=read(ROOT/c/'status.json');m=r['metrics'];print(c,r['completed'],'/40', 'F1',m['f1'],'P',m['precision'],'R',m['recall'],'caps',r['effective_cap_counts'],'reasoning',r['reasoning_response_diagnostics'],flush=True)
if __name__=='__main__':main()
