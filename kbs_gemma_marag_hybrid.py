#!/usr/bin/env python3
"""Resume MARAG by whole document, OpenRouter FP8 first, local Gemma later.
Run from RAGTree repository root with the original GPT-OSS MARAG launchers intact.
No historical files are written. No automatic backend switch or credit purchase.
"""
from __future__ import annotations
import argparse, copy, fcntl, hashlib, json, os, subprocess, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import request, error

REPO=Path(__file__).resolve().parent
ROOT=REPO/'results/kbs_gemma_local_v1/marag_hybrid_v1/out4096'
STOP=ROOT/'STOP_API.json'
REMOTE='google/gemma-4-26b-a4b-it'
LOCAL='RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic'
BASE='http://127.0.0.1:8001'
DATASETS=['eventstoryline','fincausal','docred_causal','causalbank','maven_ere']
EXPECTED=dict(zip(DATASETS,[443,967,998,1080,3516]))
CAP=4096
HASHES={
 'kbs_marag_docred_tune_final.py':'33e8ee260da9132ed0ebd08dd9ff7a15a384f91d046548afc749462ce5995eea',
 'kbs_marag_dataset_specific_bounded.py':'e6c5918880254fb7b7c30916363870a6272f4dd359d5f5bc9de2599aaa6b5356',
 'kbs_marag_causalbank_maven_diagnostic.py':'f333a2d2b1cfaed0f11923710a8f8af663a4112182f9a7899e92a164b79bd4a2',
 'kbs_marag_remaining_optimized.py':'00e55cb634c6531cc7903bc334aec227105a72f2f2335bed80c2414be82b4531',
}

def sha(x): return hashlib.sha256(x if isinstance(x,bytes) else json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)
def stop(reason):
 ROOT.mkdir(parents=True,exist_ok=True)
 try:
  fd=os.open(STOP,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 except FileExistsError:return
 with os.fdopen(fd,'w') as f:json.dump({'reason':reason,'time':time.time()},f)
 print('API STOP:',reason,flush=True)
def check_stop():
 if STOP.exists():raise RuntimeError('API stop marker present; no new API request')
def lock(path):
 path.parent.mkdir(parents=True,exist_ok=True);f=path.open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f

class NoRedirect(request.HTTPRedirectHandler):
 def redirect_request(self,*a,**kw):raise RuntimeError('Unexpected HTTP redirect')
OPENER=request.build_opener(request.ProxyHandler({}),NoRedirect())
def http(url,body=None,key=None,timeout=300):
 headers={'Content-Type':'application/json'}
 if key:headers['Authorization']='Bearer '+key
 r=request.Request(url,data=None if body is None else json.dumps(body).encode(),headers=headers)
 with OPENER.open(r,timeout=timeout) as f:return json.load(f)
def model_check():
 data=http(BASE+'/v1/models',timeout=15)
 if not any(x.get('id')==LOCAL and x.get('max_model_len')==32768 for x in data.get('data',[])):raise RuntimeError('Local FP8 model with 32768 context not available on port 8001')
def payload(messages,setting,role,backend):
 cap=min(CAP,setting['caps'][role])
 out=dict(model=REMOTE if backend=='api' else LOCAL,messages=messages,temperature=0.0,max_tokens=cap)
 if backend=='api':out.update(reasoning={'enabled':False},provider={'quantizations':['fp8'],'allow_fallbacks':True,'require_parameters':True})
 else:out['chat_template_kwargs']={'enable_thinking':False}
 return out

def transport(body,key,backend):
 if backend=='api':
  if body.get('model')!=REMOTE or not key:raise RuntimeError('Remote model or key mismatch')
  url='https://openrouter.ai/api/v1/chat/completions'
 else:
  if body.get('model')!=LOCAL:raise RuntimeError('Local model mismatch')
  url=BASE+'/v1/chat/completions';key='local-only'
 for i in range(4):
  if backend=='api':check_stop()
  try:
   data=http(url,body,key,900)
   if not data.get('choices') or data['choices'][0].get('error') or data['choices'][0].get('finish_reason')=='error':
    err=data.get('error') or (data.get('choices') or [{}])[0].get('error') or {}
    if backend=='api' and str(err.get('code')) in ('401','402','403'):stop('API response error '+str(err.get('code')))
    raise RuntimeError('No successful completion: '+str(err)[:300])
   if backend=='local':
    if data.get('model')!=LOCAL:raise RuntimeError('Unexpected local response model')
    data['provider']='local-vllm';data.setdefault('usage',{})['cost']=0.0
   else:
    if data.get('model') not in (REMOTE,REMOTE+'-20260403'):raise RuntimeError('Unexpected remote response model '+str(data.get('model')))
   return data
  except error.HTTPError as e:
   msg=e.read(1500).decode(errors='replace')
   if backend=='api' and e.code in (401,402,403):stop(f'HTTP {e.code}: {msg[:500]}')
   if e.code not in (408,429,500,502,503,504) or i==3:raise RuntimeError(f'{backend} HTTP {e.code}: {msg[:500]}') from e
  except (TimeoutError,ConnectionError,error.URLError):
   if i==3:raise
  time.sleep(2**(i+1))
 raise RuntimeError('Retry loop exhausted')

def verify_sources():
 for name,h in HASHES.items():
  p=REPO/name
  if not p.is_file() or sha(p.read_bytes())!=h:raise RuntimeError('Historical launcher missing or changed: '+name)

def child(a,ds):
 verify_sources()
 import kbs_marag_docred_tune_final as common
 import kbs_marag_dataset_specific_bounded as prior
 import kbs_marag_remaining_optimized as rem
 import kbs_marag_causalbank_maven_diagnostic as diag
 archive=common.verify();lockhash=prior.verify_locked_config(REPO)
 import yaml
 from ragtree.processing.rag.strategies.marag_relations import MARagRelationStrategy as Strategy,MARAGParams as Params,StateGraph
 from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever as Retriever
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator as Aggregator
 from ragtree.evaluation.relations.runner import evaluate_relations
 from ragtree.kg.local_graphstore import LocalGraphStore as Graph
 if StateGraph is None:raise RuntimeError('Install langgraph in postdocvenv')
 launcher=prior.load_module('hybrid_archived_launcher',common.ARCH/'scripts/run_marag_relations.py')
 builder=prior.load_module('hybrid_archived_builder',common.ARCH/'scripts/build_kg_from_preprocessed.py')
 cfg=yaml.safe_load((common.ARCH/'configs/default.yaml').read_text())
 llmc,_=launcher._build_llm_config(cfg,llm_section='marag',backend_override='openrouter',model_override=common.MODEL)
 # Historical inputs/locks are validated using the original GPT-OSS preparation code.
 if ds=='eventstoryline':
  ctx=rem.prepare(REPO,ds,cfg,launcher,builder,Graph,archive,lockhash);name=rem.NAME;setting=rem.SETTING
 elif ds=='docred_causal':
  hist=REPO/'results/kbs_provider_ab/marag_docred_tuning_v1';ident=common.read(hist/'protocol.json')
  for p,h in ident['artifacts'].items():
   if sha((REPO/p).read_bytes())!=h:raise RuntimeError('DocRED input mismatch: '+p)
  data=REPO/cfg['datasets']['preprocessed'][ds];links=REPO/'data/preprocessed/docred_causal_olink_llm_embedding_onto_docredontology.jsonl';kg=REPO/'data/kg/docred_causal__types=train_annotated_skip=0_limit=None__kg.json';ttl=REPO/cfg['ontology']['docredontology']
  docs=[d for d in common.rows(data) if d.get('type')=='dev'];shots=launcher._collect_few_shots(data,shot_type='dev',shot_num=3,shot_doc_types='all',shot_skip=0,shot_limit=None)
  if sorted({common.did(d) for d in shots})!=ident['shot_ids']:raise RuntimeError('DocRED demo mismatch')
  ctx=dict(ds=ds,docs=docs,population=list(enumerate(docs)),shots=shots,linksmap=launcher._load_ontology_links_map(links),kgmap=launcher._load_kg_doc_triples(kg),ttl=ttl,onto='docredontology',data=data,ident=ident,demo_ids=set(ident['shot_ids']),source_ids=set(),tune_ids=set(ident['tune_ids']))
  name='asym_16_8_4';setting=common.settings(name)
 else:
  ctx=prior.prepare(REPO,ds,cfg,launcher,builder,Graph,archive,lockhash)
  if ds=='causalbank':
   rank=common.read(REPO/diag.ROOT/ds/'ranking.json')['ranking'];name='dense_complete_shots'
   if rank[0][0]!=name:raise RuntimeError('CausalBank winner mismatch')
   setting=diag.VARIANTS[ds][name]
  else:
   selected=common.read(ctx['base']/'selected.json');name=selected['winner'];setting=selected['setting']
   if name!=('4k_low_noverify' if ds=='fincausal' else 'docred_transfer') or setting!=prior.CANDIDATES[ds][name] or selected['protocol_sha']!=common.sha(ctx['ident']):raise RuntimeError(ds+' historical winner mismatch')
   if ds=='maven_ere':
    last=common.read(REPO/'results/kbs_provider_ab/marag_maven_last_medium_v1/maven_ere/selected.json')
    if last['winner']!=name or last['setting']!=setting:raise RuntimeError('MAVEN final winner mismatch')
 if len(ctx['population'])!=EXPECTED[ds] or len(ctx['shots'])!=3:raise RuntimeError('Population or demo mismatch')
 if setting['kg']!='historical' or setting['rounds']!=1 or not setting['gap'] or not setting['web']:raise RuntimeError('Unexpected historical topology')
 prior.NAME=name;prior.SETTING=setting
 base=ROOT/ds;guard=lock(base/'.lock')
 identity={'version':1,'dataset':ds,'historical_identity_sha':sha(ctx['ident']),'archive':archive,'source_hashes':HASHES,'runner_sha':sha(Path(__file__).read_bytes()),'historical_variant':name,'historical_settings':setting,'gemma_cap':CAP,'temperature':0.0,'thinking':False,'api_model':REMOTE,'api_quantization':'fp8','local_model':LOCAL,'local_context':32768,'population':len(ctx['population']),'shot_rows':[common.rid(d) for d in ctx['shots']]}
 ip=base/'protocol.json'
 if ip.exists() and read(ip)!=identity:raise RuntimeError('Checkpoint protocol mismatch: '+str(ip))
 if a.backend!='status':write(ip,identity)
 ph=sha(identity);pop=ctx['population'];key=os.environ.get('OPENROUTER_API_KEY') if a.backend=='api' else None
 def rp(i,d):return base/'records'/(prior.rowid(i,d)+'.json')
 def readrec(i,d):
  r=read(rp(i,d))
  if r.get('protocol_sha')!=ph or r.get('row_hash')!=common.rid(d) or r.get('row_id')!=prior.rowid(i,d) or r.get('backend') not in ('api','local'):raise RuntimeError('Record identity mismatch '+str(rp(i,d)))
  return r
 def report():
  pairs=[(d,readrec(i,d)) for i,d in pop if rp(i,d).is_file()]
  def metric(p):return common.metrics([d for d,_ in p],[r for _,r in p],Aggregator) if p else None
  counts=Counter(r['backend'] for _,r in pairs)
  by={b:metric([(d,r) for d,r in pairs if r['backend']==b]) for b in ('api','local')}
  cost=0.;calls=0;missing=0
  for f in (base/'api'/'calls').glob('*/*.json'):
   u=read(f)['response'].get('usage') or {};c=u.get('cost');calls+=1
   if isinstance(c,(int,float)):cost+=c
   else:missing+=1
  m=dict(dataset=ds,expected=len(pop),completed=len(pairs),pending=len(pop)-len(pairs),by_backend=dict(counts),observed_api_cost_usd=cost,api_cached_calls=calls,api_calls_missing_cost=missing,partial_metrics=metric(pairs),metrics_by_backend=by,full_population=len(pairs)==len(pop),mixed_backend=len(counts)>1)
  if pairs and len(pairs)==len(pop):
   out=base/'predictions.jsonl';tmp=out.with_suffix('.tmp')
   with tmp.open('w',encoding='utf8') as f:
    for d,r in pairs:f.write(json.dumps(dict(d,pred_relations=r['pred_relations']),ensure_ascii=False)+'\n')
   os.replace(tmp,out)
   off=evaluate_relations(gold_path=ctx['data'],pred_path=out,doc_type_filter='dev' if ds=='docred_causal' else 'all',ignore_labels=['null']);c=off['counts'];mm=m['partial_metrics']
   if (c['tp'],c['fp'],c['fn'],c['num_docs_eval'])!=(mm['tp'],mm['fp'],mm['fn'],len(pop)):raise RuntimeError('Archived evaluator mismatch')
   m['official_evaluator']=off
  write(base/'status.json',m)
  print('STATUS',ds,f'{len(pairs)}/{len(pop)}',dict(counts),'F1',None if not pairs else round(m['partial_metrics']['f1'],4),'API observed USD',round(cost,5),flush=True)
  return m
 if a.backend=='status':report();return
 # Only completion transport and cap differ. The exact historical adapter and native
 # MARAG retrieval/prompt/parsing code remain in use. Cache namespace is per backend.
 common.request_for=lambda messages,s,role:payload(messages,s,role,a.backend)
 common.post=lambda body,k:transport(body,k,a.backend)
 factory=diag.make_adapter if ds=='causalbank' else prior.make_adapter
 Adapter=factory(Strategy,base/a.backend,key)
 retriever=Retriever(ontology_key=ctx['onto'],ttl_path=ctx['ttl'],include_unrestricted_properties=True,max_properties=None,max_classes=None,pick='candidates')
 def make():return Adapter(copy.copy(llmc),params=Params(max_llm_calls=10,enable_web=True,enable_wikidata=True,enable_gap_critic=True,enable_verifier=setting['verifier'],kg_max_triples=40,keep_debug=True),subontology_retriever=retriever,linking_method='llm_embedding',ontology_links_by_docid=ctx['linksmap'],kg_triples_by_docid=ctx['kgmap'])
 probe=make();kg_hits=sum(bool(probe._resolve_doc_kg_triples(d)) for _,d in pop)
 print('PREFLIGHT',ds,name,'KG coverage',kg_hits,'/',len(pop),'backend',a.backend,'roles',2+int(setting['verifier']),flush=True)
 retrieval_lock=threading.Lock()
 def work(i,d):
  f=rp(i,d)
  if f.exists():return readrec(i,d)
  if a.backend=='api':check_stop()
  s=make();s.rowid=prior.rowid(i,d);s.trace=[];s.diag=Counter();s.usage=Counter();s.labels=s._infer_relation_types_from_doc(d)
  cf=base/'contexts'/(s.rowid+'.json')
  if cf.exists():s.contexts=read(cf)
  else:
   with retrieval_lock:onto=Strategy._ontology_context(s,d)
   s.contexts={'ontology':onto,'kg':Strategy._kg_context(s,d),'web':Strategy._web_context(s,d),'wikidata':Strategy._wikidata_context(s,d)};write(cf,s.contexts)
  dd=copy.deepcopy(d);pred=s.predict_relations(dd,relation_types=s.labels,few_shots=ctx['shots'])
  expected_roles=['base','gap']+(['verifier'] if setting['verifier'] else [])
  if [t['role'] for t in s.trace]!=expected_roles:raise RuntimeError('Incomplete native agent trace; document not committed')
  rec=dict(row_hash=common.rid(d),row_id=s.rowid,document_id=common.did(d),protocol_sha=ph,backend=a.backend,variant=name,pred_relations=pred,diagnostics=dict(s.diag),usage=dict(s.usage),trace=s.trace,debug=dd.get('_debug',{}))
  write(f,rec);return rec
 selected=pop if a.sample=='all' else [pop[i] for i in sorted(set(round(j*(len(pop)-1)/max(1,int(a.sample)-1)) for j in range(int(a.sample))))]
 pending=[(i,d) for i,d in selected if not rp(i,d).exists()];print('START',ds,'selected',len(selected),'cached',len(selected)-len(pending),'pending',len(pending),flush=True)
 try:
  for j in range(0,len(pending),a.batch):
   if a.backend=='api' and STOP.exists():break
   batch=pending[j:j+a.batch];errs=[]
   with ThreadPoolExecutor(max_workers=a.workers) as pool:
    futures={pool.submit(work,i,d):prior.rowid(i,d) for i,d in batch}
    for f in as_completed(futures):
     try:f.result()
     except Exception as e:errs.append((futures[f],repr(e)))
   print('BATCH',ds,'saved',len(batch)-len(errs),'/',len(batch),'errors',len(errs),flush=True)
   if errs:
    write(base/f'last_errors_{a.backend}.json',errs)
    if a.backend=='api' and STOP.exists():break
    raise RuntimeError('Resume safe: '+repr(errs[:3]))
 finally:report()
 if a.backend=='api' and STOP.exists():raise SystemExit(75)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',required=True,choices=['api','local','status']);p.add_argument('--datasets',default='all');p.add_argument('--sample',default='all');p.add_argument('--workers',type=int,default=4,help='Per dataset');p.add_argument('--parallel',type=int,default=5,help='Number of concurrent dataset processes');p.add_argument('--batch',type=int,default=16);p.add_argument('--child',choices=DATASETS,help=argparse.SUPPRESS);a=p.parse_args()
 if min(a.workers,a.parallel,a.batch)<1 or (a.sample!='all' and not 1<=int(a.sample)<=443):p.error('Invalid worker/batch/sample setting')
 if Path.cwd()!=REPO:raise RuntimeError('Run from repository root: '+str(REPO))
 if a.child:child(a,a.child);return
 ds=DATASETS if a.datasets=='all' else list(dict.fromkeys(a.datasets.split(',')))
 if not ds or any(d not in DATASETS for d in ds):p.error('Unknown dataset')
 verify_sources();guard=lock(ROOT/'.campaign.lock')
 if a.backend=='api':
  check_stop();key=os.environ.get('OPENROUTER_API_KEY')
  if not key:raise RuntimeError('Source OpenRouter environment first')
  info=http('https://openrouter.ai/api/v1/key',key=key,timeout=30).get('data',{});print('KEY LIMIT REMAINING USD:',info.get('limit_remaining'),'KEY USAGE USD:',info.get('usage'),flush=True)
  if info.get('limit_remaining') is not None and info['limit_remaining']<=0:stop('API key limit exhausted before launch');raise SystemExit(75)
 elif a.backend=='local':model_check()
 print('CAMPAIGN',a.backend,'datasets',ds,'max parallel documents',min(a.parallel,len(ds))*a.workers,flush=True)
 def launch(d):
  cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--backend',a.backend,'--sample',a.sample,'--workers',str(a.workers),'--batch',str(a.batch),'--child',d]
  with (ROOT/f'{d}.{a.backend}.log').open('a',encoding='utf8') as out:return subprocess.call(cmd,stdout=out,stderr=subprocess.STDOUT)
 with ThreadPoolExecutor(max_workers=a.parallel) as pool:
  fs={pool.submit(launch,d):d for d in ds};rc={}
  for f in as_completed(fs):
   d=fs[f];rc[d]=f.result();print('DATASET EXIT',d,rc[d],flush=True)
 summary={d:read(ROOT/d/'status.json') for d in ds if (ROOT/d/'status.json').is_file()};write(ROOT/'campaign_status.json',summary)
 for d,m in summary.items():print(d,m['completed'],'/',m['expected'],'backends',m['by_backend'],'F1',None if not m['partial_metrics'] else round(m['partial_metrics']['f1'],4),flush=True)
 print('TOTAL',sum(m['completed'] for m in summary.values()),'/',sum(EXPECTED[d] for d in ds),'observed API USD',round(sum(m['observed_api_cost_usd'] for m in summary.values()),4),flush=True)
 if any(rc.values()):raise SystemExit(75 if STOP.exists() and a.backend=='api' else 1)
if __name__=='__main__':main()
