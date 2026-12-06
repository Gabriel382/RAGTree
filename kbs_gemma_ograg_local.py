#!/usr/bin/env python3
"""Original OG-RAG retrieval and parser, explicit 3-shot reproduction; local Gemma FP8."""
import argparse, collections, concurrent.futures as cf, fcntl, hashlib, json, os, re, sys, time
from pathlib import Path
from urllib import request
ROOT=Path(__file__).resolve().parent
ARCH=ROOT/'kbs_supp_original'
SHOT_TYPES={'eventstoryline':'all','fincausal':'train.csv','docred_causal':'dev','causalbank':'resulted_from','maven_ere':'train'}
ONTO={'eventstoryline':'owltime','fincausal':'fibocoreplus','docred_causal':'docredontology','causalbank':'wordnetfull','maven_ere':'EventKG'}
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
def rows(path):
 with Path(path).open(encoding='utf8') as f:return [json.loads(l) for l in f if l.strip()]
def alignment(d):return digest({k:d.get(k) for k in ('document_id','id','type','title','text','sentences','entities','relations')})
# IDs and order from the completed GPT-OSS OG-RAG campaign log.
SHOT_IDS={
 'eventstoryline':['EventStoryLine - 1_10ecbplus','EventStoryLine - 1_11ecbplus','EventStoryLine - 1_12ecbplus'],
 'fincausal':['FinCausal - a39155e8dec741b9','FinCausal - a39155e8dec741b9','FinCausal - e5f6f22cf77ec792'],
 'docred_causal':['DocRED - 39e574424a501d33','DocRED - 00788364adf6ddea','DocRED - a5bb5cc725208e81'],
 'causalbank':['CausalBank - e324949663db4295','CausalBank - 1888564a59facd05','CausalBank - cf8297eed0ceeb3d'],
 'maven_ere':['MAVEN_ERE - 551c33b915b4eb70','MAVEN_ERE - 2002c29914e6d8b5','MAVEN_ERE - b9c7a237df1cee08']}
def collect_shots(docs,ds):
 typ=SHOT_TYPES[ds];selected=[];used=set()
 for want in SHOT_IDS[ds]:
  for i,d in enumerate(docs):
   if i not in used and did(d)==want and (typ=='all' or d.get('type')==typ) and isinstance(d.get('relations'),dict) and d['relations']:
    selected.append(d);used.add(i);break
  else:raise RuntimeError('Missing historical demonstration row '+ds+' '+want)
 return selected

def native_parse(s,answer,d,labels,alias=False):
 obj=s._extract_json_object(answer)
 if not isinstance(obj,dict):return {r:[] for r in labels},False
 if alias:
  # Secondary diagnostic only; exact PID aliases from supplied schema, never from gold pairs.
  import copy
  obj=copy.deepcopy(obj);mp=collections.defaultdict(list)
  for r in labels:
   m=re.fullmatch(r'(P\d+) : .+',r)
   if m:mp[m.group(1)].append(r)
  for key in list(obj):
   if key not in labels and len(mp.get(key,[]))==1 and isinstance(obj[key],list):
    canonical=mp[key][0];existing=obj.get(canonical,[])
    if isinstance(existing,list):obj[canonical]=existing+obj.pop(key)
 return s._normalize_relation_dict(s._normalize_pred_endpoints_to_entity_ids(d,obj,labels,keep_debug=True),labels),True

def run_dataset(a,ds,cfg,llm,Strategy,Params,runner,Agg,archive,server,out):
 onto=ONTO[ds];raw=ROOT/cfg['datasets']['preprocessed'][ds];path=ROOT/f'data/preprocessed/{ds}_olink_llm_embedding_onto_{onto}.jsonl';ttl=ROOT/cfg['ontology'][onto]
 rawpop=population(raw,ds,runner);linkedpop=population(path,ds,runner)
 if collections.Counter(alignment(d) for _,d in linkedpop)!=collections.Counter(alignment(d) for _,d in rawpop):raise RuntimeError('Linked/raw evaluation population mismatch '+ds)
 # Original launcher merges external ontology links by document_id (last occurrence wins).
 # Keep that behavior, including duplicate IDs; do not silently substitute row-level links.
 links={did(d):d['ontology_links'] for d in rows(path) if did(d) and 'ontology_links' in d}
 pop=[(i,dict(d,ontology_links=links[did(d)]) if did(d) in links else d) for i,d in rawpop]
 shots=collect_shots(rows(raw),ds);shot_ids={did(d) for d in shots}
 if any(not isinstance(d.get('ontology_links'),dict) for _,d in pop):raise RuntimeError('Missing ontology links '+ds)
 for _,d in pop:
  meta=d['ontology_links'].get('_meta',{})
  if isinstance(meta,dict) and meta.get('ontology_key') not in (None,onto):raise RuntimeError('Wrong link ontology '+ds)
 rc=cfg.get('ograg',{}).get('retrieval',{});retr_opts=dict(top_k_entities=int(rc.get('top_k_entities',6)),max_ontology_lines=int(rc.get('max_ontology_lines',200)),include_labels=bool(rc.get('include_labels',True)),include_comments=bool(rc.get('include_comments',True)),include_types=bool(rc.get('include_types',True)))
 strategy_opts=dict(ontology_key=onto,linking_method='llm_embedding')
 # Original OG-RAG launcher uses the native per-document relation schema, not the general runner's DocRED augmentation.
 rel=None
 target=out/ds;target.mkdir(parents=True,exist_ok=True)
 ident=dict(archive_sha=archive,runner_sha=fhash(__file__),dataset=ds,input_sha=fhash(path),raw_sha=fhash(raw),ontology_sha=fhash(ttl),ontology=str(ttl.relative_to(ROOT)),schema_sha=digest('native per-document relation keys, including DocRED'),system_prompt_sha=digest(llm.system_prompt),model=MODEL,backend='local_vllm',port=a.port,server=server,temperature=0.0,max_tokens=a.max_tokens,thinking=False,shots=3,shot_type=SHOT_TYPES[ds],shot_ids=[did(d) for d in shots],shot_hashes=[digest(d) for d in shots],method='original native OG-RAG plus three explicit historical demonstrations',population_size=len(pop),population_sha=digest([(i,digest(d)) for i,d in pop]),retrieval=retr_opts,strategy=strategy_opts,parser='native OG-RAG JSON extraction and endpoint normalization; secondary unambiguous DocRED PID alias metric',link_merge='original doc_id last occurrence wins')
 chosen=pop if a.sample=='all' else [(i,d) for i,d in pop if did(d) not in shot_ids and d.get('entities') and any(d['relations'].values())][:int(a.sample)]
 if not chosen or (a.sample!='all' and len(chosen)!=int(a.sample)):raise RuntimeError('Insufficient eligible pilot rows '+ds)
 print(f'{ds}: {len(chosen)}/{len(pop)} rows; ontology={onto}; 3-shot source={SHOT_TYPES[ds]}; ids={[did(d) for d in shots]}; retrieval={retr_opts}; output {target}',flush=True)
 if not a.execute:return
 ip=target/'protocol.json'
 if ip.exists() and load(ip)!=ident:raise RuntimeError('Protocol mismatch: '+str(ip))
 write(ip,ident);protocol=digest(ident)
 params=Params(ontology_ttl_path=ttl,**strategy_opts,**retr_opts)
 class Adapter(Strategy):
  def _init_llm_client(self):return None
  def _call_llm(self,messages):raise RuntimeError('Direct native inference disabled; use isolated localhost transport')
 # One shared, read-only TTL index per dataset, initialized before worker threads.
 shared=Adapter(llm,params=params)
 def rp(i,d):return target/'rows'/f'{i:06d}-{digest(d)[:24]}'/'record.json'
 def get(i,d):
  r=load(rp(i,d))
  if r['protocol_sha']!=protocol or r['row_sha']!=digest(d) or r['index']!=i or not isinstance(r['pred_relations'],dict):raise RuntimeError('Record identity mismatch')
  return r
 pending=[(i,d) for i,d in chosen if not rp(i,d).exists()];cached=len(chosen)-len(pending)
 # Load graph once, before parallel reads; avoid redundant TTL parsing by workers.
 if pending and not a.reuse_only:
  t=time.monotonic();print(ds,'loading original TTL string index',flush=True);shared._ensure_index();print(ds,'TTL lines',len(shared._ttl_index._lines),'load_seconds',round(time.monotonic()-t,2),flush=True)
 def work(i,d):
  p=rp(i,d)
  if p.exists():return get(i,d)
  s=shared;labels=s._infer_relation_types_from_doc(d)
  reqp=p.parent/'request.json';cp=p.parent/'call.json'
  if reqp.exists():
   rq=load(reqp)
   if rq['protocol_sha']!=protocol or rq['row_sha']!=digest(d) or rq['request_sha']!=digest(rq['request']) or rq['labels']!=labels:raise RuntimeError('Request identity mismatch')
  else:
   if a.reuse_only:raise RuntimeError('No cached request '+str(reqp))
   t=time.monotonic();ctx=s._build_ontology_context(d);uris=s._collect_linked_uris(d);messages=s._build_messages(d,labels,ontology_ctx=ctx,few_shots=shots)
   if s._few_shot_block(shots).count('### Demo ')!=3:raise RuntimeError('Expected exactly three examples')
   body={'model':MODEL,'messages':messages,'temperature':0.0,'max_tokens':a.max_tokens,'chat_template_kwargs':{'enable_thinking':False}}
   empty=ctx in ('(no ontology links available for this document)','(ontology links found, but no TTL lines matched the linked URIs)')
   rq=dict(protocol_sha=protocol,row_sha=digest(d),request_sha=digest(body),request=body,labels=labels,retrieval=dict(linked_uris=len(uris),context_lines=0 if empty else len(ctx.splitlines()),context_chars=0 if empty else len(ctx),seconds=time.monotonic()-t));write(reqp,rq)
  body=rq['request']
  if cp.exists():
   trace=load(cp)
   if trace['protocol_sha']!=protocol or trace['request_sha']!=rq['request_sha'] or trace['request']!=body:raise RuntimeError('Call identity mismatch')
  else:
   if a.reuse_only:raise RuntimeError('No cached response '+str(cp))
   t=time.monotonic();response=api(a.port,'chat/completions',body);choices=response.get('choices') or []
   if not choices or choices[0].get('error') or choices[0].get('finish_reason') in ('error','abort'):raise RuntimeError('Local model error: '+str(response)[:500])
   trace=dict(protocol_sha=protocol,request_sha=rq['request_sha'],request=body,response=response,seconds=time.monotonic()-t);write(cp,trace)
  response=trace['response'];ch=response['choices'][0];answer=(ch.get('message') or {}).get('content') or ''
  if not isinstance(answer,str):raise RuntimeError('Invalid response content type')
  pred,valid=native_parse(s,answer,d,labels);alias_pred,_=native_parse(s,answer,d,labels,alias=ds=='docred_causal')
  try:bare=isinstance(json.loads(answer),dict)
  except (ValueError,TypeError):bare=False
  r=dict(protocol_sha=protocol,row_sha=digest(d),index=i,document_id=did(d),pred_relations=pred,alias_pred_relations=alias_pred,native_json_valid=valid,bare_json_valid=bare,finish_reason=ch.get('finish_reason'),usage=response.get('usage') or {},seconds=trace['seconds'],retrieval=rq['retrieval']);write(p,r);return r
 print(f'{ds}: cached={cached} pending={len(pending)}',flush=True);done=cached
 for pos in range(0,len(pending),a.batch):
  batch=pending[pos:pos+a.batch];errors=[]
  with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
   fs={pool.submit(work,i,d):(i,did(d)) for i,d in batch}
   for f in cf.as_completed(fs):
    try:f.result();done+=1
    except Exception as e:errors.append((fs[f],repr(e)))
  print(f'{ds}: cumulative {done}/{len(chosen)}; errors={len(errors)}',flush=True)
  if errors:write(target/'last_errors.json',errors);raise RuntimeError('Resume same command: '+repr(errors[:3]))
 agg=Agg(ignore_labels={'null'});aa=Agg(ignore_labels={'null'});ind=Agg(ignore_labels={'null'});ia=Agg(ignore_labels={'null'});overlap=0;usage=collections.Counter();diag=collections.Counter();retrstats=collections.Counter();evaldir=target/f'eval_{len(chosen)}';evaldir.mkdir(parents=True,exist_ok=True);tmp=evaldir/'predictions.tmp'
 with tmp.open('w',encoding='utf8') as f:
  for i,d in chosen:
   r=get(i,d);pred=r['pred_relations'];ap=r['alias_pred_relations'];agg.update(gold_relations=d['relations'],pred_relations=pred);aa.update(gold_relations=d['relations'],pred_relations=ap);f.write(json.dumps(dict(d,pred_relations=pred),ensure_ascii=False)+'\n')
   if did(d) in shot_ids:overlap+=1
   else:ind.update(gold_relations=d['relations'],pred_relations=pred);ia.update(gold_relations=d['relations'],pred_relations=ap)
   diag['native_json_valid']+=r['native_json_valid'];diag['native_json_invalid']+=not r['native_json_valid'];diag['bare_json_valid']+=r['bare_json_valid'];diag['truncated']+=r['finish_reason']=='length'
   for k,v in r['usage'].items():
    if isinstance(v,(int,float)):usage[k]+=v
   for k,v in r['retrieval'].items():retrstats[k]+=v
   diag['nonempty_context']+=r['retrieval']['context_lines']>0;diag['has_linked_uris']+=r['retrieval']['linked_uris']>0
 os.replace(tmp,evaldir/'predictions.jsonl');m=agg.compute_metrics();report=dict(dataset=ds,n=len(chosen),population=len(pop),protocol_sha=protocol,metrics=m,alias_metrics=aa.compute_metrics(),demo_overlap=overlap,excluding_demo_ids=dict(n_docs=len(chosen)-overlap,metrics=ind.compute_metrics(),alias_metrics=ia.compute_metrics()),usage=dict(usage),diagnostics=dict(diag),retrieval_totals=dict(retrstats),api_cost_usd=0);write(evaldir/'metrics.json',report)
 print('OGRAG COMPLETE:',ds,json.dumps(m['micro']),'alias',json.dumps(report['alias_metrics']['micro']),'diagnostics',dict(diag),evaldir/'metrics.json',flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',default='all');p.add_argument('--sample',default='5');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--port',type=int,default=8001);p.add_argument('--max-tokens',type=int,default=4096);p.add_argument('--execute',action='store_true');p.add_argument('--reuse-only',action='store_true');a=p.parse_args()
 if a.workers<1 or a.batch<1 or not 1<=a.port<=65535 or a.max_tokens<1 or (a.sample!='all' and (not a.sample.isdecimal() or int(a.sample)<1)):p.error('Invalid numeric argument')
 datasets=list(SIZES) if a.datasets=='all' else a.datasets.split(',')
 if not datasets or len(set(datasets))!=len(datasets) or any(d not in SIZES for d in datasets):p.error('Invalid datasets')
 if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from repository root: '+str(ROOT))
 archive=verify();import yaml
 from ragtree.processing.orchestrators import relations_runner as runner
 from ragtree.processing.rag.strategies.ograg_relations import OGRagRelationStrategy, OGRagParams
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator
 cfg=yaml.safe_load(read(ARCH/'configs/default.yaml'))
 llm=runner._build_llm_config_from_yaml(cfg=cfg,sections=runner.RunnerLLMSections(llm_section='ograg',prompt_section='ograg',system_prompt_key='ograg_docre'),backend_override='vllm',model_override=MODEL)
 models=api(a.port,'models');matches=[m for m in models.get('data',[]) if m.get('id')==MODEL]
 if len(matches)!=1:raise RuntimeError('Expected local Gemma FP8 model; got '+str(models)[:1000])
 server={k:matches[0].get(k) for k in ('id','root','parent','max_model_len')}
 if not isinstance(server['max_model_len'],int) or server['max_model_len']<=a.max_tokens:raise RuntimeError('Insufficient model context')
 print('LOCAL MODEL VERIFIED:',server,'no paid API',flush=True)
 out=ROOT/'results/kbs_gemma_local_v1/ograg_3shot_native'/f'out{a.max_tokens}';out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for ds in datasets:run_dataset(a,ds,cfg,llm,OGRagRelationStrategy,OGRagParams,runner,RelationEvalAggregator,archive,server,out)
if __name__=='__main__':main()
