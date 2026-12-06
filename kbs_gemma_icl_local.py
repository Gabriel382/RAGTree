#!/usr/bin/env python3
"""Original RAGTree 3-shot ICL, isolated Gemma FP8 localhost runner."""
import argparse, collections, concurrent.futures as cf, fcntl, hashlib, json, os, re, sys, time
from pathlib import Path
from urllib import request
ROOT=Path(__file__).resolve().parent
ARCH=ROOT/'kbs_supp_original'
SHOT_TYPES={'eventstoryline':'full','fincausal':'train.csv','docred_causal':'train_annotated','causalbank':'resulted_from','maven_ere':'train'}
MODEL='RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic'
SIZES={'eventstoryline':443,'fincausal':967,'docred_causal':998,'causalbank':1080,'maven_ere':3516}
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def read(p):return Path(p).read_text(encoding='utf8')
def load(p):return json.loads(read(p))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');os.replace(t,p)
def fhash(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def verify():
 m=load(ARCH/'SHA256_MANIFEST.json')
 for p,h in m.items():
  if fhash(ARCH/p)!=h:raise RuntimeError('Archive mismatch '+p)
 sys.path.insert(0,str(ARCH));import ragtree
 if not Path(ragtree.__file__).resolve().is_relative_to(ARCH):raise RuntimeError('Wrong source loaded')
 print('ORIGINAL SOURCE VERIFIED:',len(m),'files',flush=True);return digest(m)
def api(port,path,body=None):
 class NoRedirect(request.HTTPRedirectHandler):
  def redirect_request(self,*args,**kwargs):raise RuntimeError('Redirect refused')
 req=request.Request(f'http://127.0.0.1:{port}/v1/{path}',data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer dummy'})
 with request.build_opener(request.ProxyHandler({}),NoRedirect()).open(req,timeout=900) as f:return json.load(f)
def did(d):return str(d.get('document_id') or d.get('id') or '')
def population(path,ds,runner):
 typ='dev' if ds=='docred_causal' else 'all';pop=[]
 with Path(path).open(encoding='utf8') as f:
  for i,line in enumerate(x for x in f if x.strip()):
   d=json.loads(line)
   if runner._doc_type_matches(d,typ):pop.append((i,d))
 if len(pop)!=SIZES[ds] or any(not did(d) or not isinstance(d.get('relations'),dict) for _,d in pop):raise RuntimeError(f'{ds}: unexpected population {len(pop)} != {SIZES[ds]} or invalid rows')
 return pop
def collect_shots(path,ds):
 # Exact selection rule from scripts/run_icl_baseline.py; notebook uses 3.
 shots=[]
 with Path(path).open(encoding='utf8') as f:
  for line in f:
   if not line.strip():continue
   d=json.loads(line)
   if d.get('type')==SHOT_TYPES[ds] and isinstance(d.get('relations'),dict) and d['relations']:
    shots.append(d)
    if len(shots)==3:break
 if len(shots)!=3 or any(not did(d) for d in shots):raise RuntimeError('Missing ICL examples '+ds)
 return shots

def json_status(s):
 if not s.strip():return 'empty'
 try:return 'json_object' if isinstance(json.loads(s),dict) else 'not_object'
 except (ValueError,TypeError):return 'invalid_json'
def unwrap(s):
 # Only a single complete outer Markdown fence, never repair the inner JSON.
 m=re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*\s*",s,flags=re.I|re.S)
 return (m.group(1),True) if m else (s,False)
def run_dataset(a,ds,path,pop,rel,llm,Strategy,runner,Agg,archive,server,out):
 shots=collect_shots(path,ds);shot_ids={did(d) for d in shots}
 target=out/ds;target.mkdir(parents=True,exist_ok=True)
 ident=dict(archive_sha=archive,runner_sha=fhash(__file__),dataset=ds,input_sha=fhash(path),schema_sha=digest(rel),system_prompt_sha=digest(llm.system_prompt),model=MODEL,backend='local_vllm',port=a.port,server=server,temperature=0.0,max_tokens=a.max_tokens,thinking=False,shots=3,shot_type=SHOT_TYPES[ds],shot_ids=[did(d) for d in shots],shot_hashes=[digest(d) for d in shots],method='original native ICL',population_size=len(pop),population_sha=digest([(i,digest(d)) for i,d in pop]),parser='original strict json with native aliases')
 ident['parser']='single outer Markdown fence removal then unchanged native parser; strict separately scored'
 # Pilot intentionally chooses annotated non-demonstration rows; full benchmark unchanged.
 chosen=pop if a.sample=='all' else [(i,d) for i,d in pop if did(d) not in shot_ids and d.get('entities') and any(d['relations'].values())][:int(a.sample)]
 if not chosen or (a.sample!='all' and len(chosen)!=int(a.sample)):raise RuntimeError('Insufficient eligible pilot rows '+ds)
 print(f'{ds}: selected {len(chosen)}/{len(pop)} rows; 3-shot; source={SHOT_TYPES[ds]}; ids={[did(d) for d in shots]}; output {target}',flush=True)
 if not a.execute:return
 ip=target/'protocol.json'
 if ip.exists() and load(ip)!=ident:raise RuntimeError('Protocol mismatch: '+str(ip))
 write(ip,ident);protocol=digest(ident)
 class Adapter(Strategy):
  def _init_llm_client(self):return None
 def rp(i,d):return target/'rows'/f'{i:06d}-{digest(d)[:24]}'/'record.json'
 def get(i,d):
  r=load(rp(i,d))
  if r['protocol_sha']!=protocol or r['row_sha']!=digest(d) or r['index']!=i or not isinstance(r['pred_relations'],dict):raise RuntimeError('Record identity mismatch')
  return r
 def work(i,d):
  p=rp(i,d)
  if p.exists():return get(i,d)
  s=Adapter(llm);labels=runner._determine_relation_types_for_doc(d,None)
  if rel is not None:labels=runner._augment_docred_relation_types(labels,rel)
  messages=s._build_messages_with_icl(d,labels,few_shots=shots)
  if [m['role'] for m in messages]!=['system','user','assistant','user','assistant','user','assistant','user']:raise RuntimeError('Expected exactly three demonstration turns')
  body={'model':MODEL,'messages':messages,'temperature':0.0,'max_tokens':a.max_tokens,'chat_template_kwargs':{'enable_thinking':False}}
  rq=digest(body);cp=p.parent/'call.json'
  if cp.exists():
   trace=load(cp)
   if trace['protocol_sha']!=protocol or trace['request_sha']!=rq or trace['request']!=body:raise RuntimeError('Call identity mismatch')
  else:
   if a.reuse_only:raise RuntimeError('No cached response: '+str(cp))
   t=time.monotonic();response=api(a.port,'chat/completions',body)
   choices=response.get('choices') or []
   if not choices or choices[0].get('error') or choices[0].get('finish_reason') in ('error','abort'):raise RuntimeError('Local model error: '+str(response)[:500])
   trace=dict(protocol_sha=protocol,request_sha=rq,request=body,response=response,seconds=time.monotonic()-t);write(cp,trace)
  response=trace['response'];ch=response['choices'][0];msg=ch.get('message') or {};answer=msg.get('content') or ''
  if not isinstance(answer,str):raise RuntimeError('Invalid response content type')
  clean,unwrapped=unwrap(answer)
  pred=s._parse_llm_output(clean,labels)
  strict=s._parse_llm_output(answer,labels)
  r=dict(protocol_sha=protocol,row_sha=digest(d),index=i,document_id=did(d),pred_relations=pred,strict_pred_relations=strict,strict_json_status=json_status(answer),unwrapped=unwrapped,reused_legacy='reused_from' in trace,finish_reason=ch.get('finish_reason'),json_status=json_status(clean),usage=response.get('usage') or {},seconds=trace['seconds']);write(p,r);return r
 pending=[(i,d) for i,d in chosen if not rp(i,d).exists()];cached=len(chosen)-len(pending);print(f'{ds}: cached={cached} pending={len(pending)}',flush=True)
 done=cached
 for pos in range(0,len(pending),a.batch):
  batch=pending[pos:pos+a.batch];errors=[]
  with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
   futures={pool.submit(work,i,d):(i,did(d)) for i,d in batch}
   for f in cf.as_completed(futures):
    try:f.result();done+=1
    except Exception as e:errors.append((futures[f],repr(e)))
  print(f'{ds}: cumulative {done}/{len(chosen)}; errors={len(errors)}',flush=True)
  if errors:write(target/'last_errors.json',errors);raise RuntimeError('Resume same command: '+repr(errors[:3]))
 agg=Agg(ignore_labels={'null'});strict_agg=Agg(ignore_labels={'null'});ind=Agg(ignore_labels={'null'});ind_strict=Agg(ignore_labels={'null'});overlap=0;usage=collections.Counter();diag=collections.Counter();evaldir=target/f'eval_{len(chosen)}';evaldir.mkdir(parents=True,exist_ok=True);tmp=evaldir/'predictions.tmp'
 with tmp.open('w',encoding='utf8') as f:
  for i,d in chosen:
   r=get(i,d);pred=r['pred_relations'];agg.update(gold_relations=d['relations'],pred_relations=pred);f.write(json.dumps(dict(d,pred_relations=pred),ensure_ascii=False)+'\n')
   strict_agg.update(gold_relations=d['relations'],pred_relations=r['strict_pred_relations'])
   if did(d) in shot_ids:overlap+=1
   else:
    ind.update(gold_relations=d['relations'],pred_relations=pred);ind_strict.update(gold_relations=d['relations'],pred_relations=r['strict_pred_relations'])
   diag[r['json_status']]+=1;diag['strict_'+r['strict_json_status']]+=1;diag['unwrapped']+=r['unwrapped'];diag['reused_legacy']+=r['reused_legacy'];diag['truncated']+=r['finish_reason']=='length'
   for k,v in r['usage'].items():
    if isinstance(v,(int,float)):usage[k]+=v
 os.replace(tmp,evaldir/'predictions.jsonl');m=agg.compute_metrics();report=dict(dataset=ds,n=len(chosen),population=len(pop),protocol_sha=protocol,metrics=m,strict_metrics=strict_agg.compute_metrics(),demo_overlap=overlap,excluding_demo_ids=dict(n_docs=len(chosen)-overlap,metrics=ind.compute_metrics(),strict_metrics=ind_strict.compute_metrics()),usage=dict(usage),diagnostics=dict(diag),api_cost_usd=0);write(evaldir/'metrics.json',report)
 print('ICL COMPLETE:',ds,json.dumps(m['micro']), 'strict',json.dumps(report['strict_metrics']['micro']),'diagnostics',dict(diag),evaldir/'metrics.json',flush=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',default='all');p.add_argument('--sample',default='5');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--port',type=int,default=8001);p.add_argument('--max-tokens',type=int,default=4096);p.add_argument('--execute',action='store_true');p.add_argument('--reuse-only',action='store_true',help='Never generate new responses');a=p.parse_args()
 if a.workers<1 or a.batch<1 or not 1<=a.port<=65535 or a.max_tokens<1 or (a.sample!='all' and (not a.sample.isdecimal() or int(a.sample)<1)):p.error('Invalid numeric argument')
 datasets=list(SIZES) if a.datasets=='all' else a.datasets.split(',')
 if not datasets or len(set(datasets))!=len(datasets) or any(d not in SIZES for d in datasets):p.error('Invalid datasets')
 if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from repository root: '+str(ROOT))
 archive=verify();import yaml
 from ragtree.processing.orchestrators import relations_runner as runner
 from ragtree.processing.rag.strategies.baseline_icl import ICLRelationStrategy
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator
 cfg=yaml.safe_load(read(ARCH/'configs/default.yaml'))
 llm=runner._build_llm_config_from_yaml(cfg=cfg,sections=runner.RunnerLLMSections(llm_section='icl',prompt_section='baseline',system_prompt_key='causal_relations'),backend_override='vllm',model_override=MODEL)
 models=api(a.port,'models');matches=[m for m in models.get('data',[]) if m.get('id')==MODEL]
 if len(matches)!=1:raise RuntimeError('Expected local Gemma FP8 model; got '+str(models)[:1000])
 server={k:matches[0].get(k) for k in ('id','root','parent','max_model_len')}
 if not isinstance(server['max_model_len'],int) or server['max_model_len']<=a.max_tokens:raise RuntimeError('Insufficient model context')
 print('LOCAL MODEL VERIFIED:',server, 'no paid API',flush=True)
 out=ROOT/'results/kbs_gemma_local_v1/icl_3shot_normalized'/f'out{a.max_tokens}';out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for ds in datasets:
   path=ROOT/cfg['datasets']['preprocessed'][ds];pop=population(path,ds,runner);rel=runner._load_docred_rel_info(cfg) if ds=='docred_causal' else None
   if ds=='docred_causal' and not rel:raise RuntimeError('Missing DocRED schema')
   run_dataset(a,ds,path,pop,rel,llm,ICLRelationStrategy,runner,RelationEvalAggregator,archive,server,out)
if __name__=='__main__':main()
