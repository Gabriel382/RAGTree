#!/usr/bin/env python3
"""Original GrOWL-RAG retrieval, prompts and native parser; explicit three-shot repair; localhost Gemma FP8."""
import argparse, collections, concurrent.futures as cf, fcntl, hashlib, json, os, re, sys, time
from pathlib import Path
from urllib import request
import kbs_ontology_repaired_common as fixed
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
def collect_shots(docs,ds):
 typ=SHOT_TYPES[ds]
 shots=[d for d in docs if (typ=='all' or d.get('type')==typ) and isinstance(d.get('relations'),dict) and d['relations']][:3]
 if len(shots)!=3 or any(not did(d) for d in shots):raise RuntimeError('Missing three original-style examples '+ds)
 return shots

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
 return s._normalize_relation_dict(s._normalize_pred_endpoints_to_entity_ids(d,obj,labels,keep_debug=False),labels),True

def run_dataset(a,ds,cfg,llm,Strategy,Retriever,runner,Agg,archive,server,out):
 onto=ONTO[ds];raw=ROOT/cfg['datasets']['preprocessed'][ds];path,repair_manifest=fixed.linked_path(ROOT,ds,cfg,archive);ttl=ROOT/cfg['ontology'][onto]
 linkedpop=population(path,ds,runner);rawpop=population(raw,ds,runner);pop=fixed.align_rows(rawpop,linkedpop,ds)
 docs=rows(path);shots=collect_shots(docs,ds);del docs
 shot_ids={did(d) for d in shots};rel=runner._load_docred_rel_info(cfg) if ds=='docred_causal' else None
 if ds=='docred_causal' and not rel:raise RuntimeError('Missing DocRED relation schema')
 if any(not isinstance(d.get('ontology_links'),dict) for _,d in pop):raise RuntimeError('Missing ontology links '+ds)
 for _,d in pop:
  meta=d['ontology_links'].get('_meta',{})
  if isinstance(meta,dict) and meta.get('ontology_key') not in (None,onto):raise RuntimeError('Wrong link ontology '+ds)
 gc=cfg.get('growlrag',{});rc=gc.get('retrieval',{});retr_opts=dict(include_unrestricted_properties=bool(rc.get('include_unrestricted_properties',True)),max_properties=rc.get('max_properties'),max_classes=rc.get('max_classes'),pick=rc.get('pick','candidates'))
 strategy_opts=dict(ontology_key=onto,linking_method=gc.get('linking_method','llm_embedding'),include_ttl=bool(gc.get('include_ttl',True)),include_structured_fragment=bool(gc.get('include_structured_fragment',True)),max_sentences_in_prompt=gc.get('max_sentences_in_prompt'))
 target=out/ds;target.mkdir(parents=True,exist_ok=True)
 ident=dict(archive_sha=archive,runner_sha=fhash(__file__),dataset=ds,input_sha=fhash(path),raw_sha=fhash(raw),ontology_sha=fhash(ttl),ontology=str(ttl.relative_to(ROOT)),schema_sha=digest(rel),system_prompt_sha=digest(llm.system_prompt),model=MODEL,backend='local_vllm',port=a.port,server=server,temperature=0.0,max_tokens=a.max_tokens,thinking=False,shots=3,shot_type=SHOT_TYPES[ds],shot_ids=[did(d) for d in shots],shot_hashes=[digest(d) for d in shots],method='native GrOWL-RAG with repaired ontology links',repair_manifest_sha=repair_manifest,repair_helper_sha=fhash(fixed.__file__),population_size=len(pop),population_sha=digest([(i,digest(d)) for i,d in pop]),retrieval=retr_opts,strategy=strategy_opts,parser='native GrOWL robust JSON extraction and native endpoint normalization, exact relation labels; secondary unambiguous DocRED PID alias metric')
 chosen=pop if a.sample=='all' else [(i,d) for i,d in pop if did(d) not in shot_ids and d.get('entities') and any(d['relations'].values())][:int(a.sample)]
 if not chosen or (a.sample!='all' and len(chosen)!=int(a.sample)):raise RuntimeError('Insufficient eligible pilot rows '+ds)
 print(f'{ds}: {len(chosen)}/{len(pop)} rows; ontology={onto}; 3-shot source={SHOT_TYPES[ds]}; ids={[did(d) for d in shots]}; retrieval={retr_opts}; output {target}',flush=True)
 if not a.execute:return
 ip=target/'protocol.json'
 if ip.exists() and load(ip)!=ident:raise RuntimeError('Protocol mismatch: '+str(ip))
 write(ip,ident);protocol=digest(ident)
 retr=Retriever(ontology_key=onto,ttl_path=ttl,**retr_opts)
 class Adapter(Strategy):
  def _init_llm_client(self):return None
  def _call_llm(self,messages):raise RuntimeError('Direct native inference disabled; use isolated localhost transport')
 def rp(i,d):return target/'rows'/f'{i:06d}-{digest(d)[:24]}'/'record.json'
 def get(i,d):
  r=load(rp(i,d))
  if r['protocol_sha']!=protocol or r['row_sha']!=digest(d) or r['index']!=i or not isinstance(r['pred_relations'],dict):raise RuntimeError('Record identity mismatch')
  return r
 pending=[(i,d) for i,d in chosen if not rp(i,d).exists()];cached=len(chosen)-len(pending)
 # Load graph once, before parallel reads; avoid redundant TTL parsing by workers.
 if pending and not a.reuse_only:
  t=time.monotonic();print(ds,'loading original ontology graph',flush=True);g=retr.graph;fast=fixed.optimize_growl(retr,g);print(ds,'ontology triples',len(g),'load_seconds',round(time.monotonic()-t,2),'empty_property_scan_optimized',fast,flush=True)
 def work(i,d):
  p=rp(i,d)
  if p.exists():return get(i,d)
  s=Adapter(llm,retriever=retr,**strategy_opts);labels=runner._determine_relation_types_for_doc(d,None)
  if rel is not None:labels=runner._augment_docred_relation_types(labels,rel)
  reqp=p.parent/'request.json';cp=p.parent/'call.json'
  if reqp.exists():
   rq=load(reqp)
   if rq['protocol_sha']!=protocol or rq['row_sha']!=digest(d) or rq['request_sha']!=digest(rq['request']) or rq['labels']!=labels:raise RuntimeError('Request identity mismatch')
  else:
   if a.reuse_only:raise RuntimeError('No cached request '+str(reqp))
   t=time.monotonic();fragment=retr.retrieve(ontology_links=d['ontology_links'],method=strategy_opts['linking_method'],params={});messages=s._build_messages(d,labels,fragment,few_shots=shots)
   if s._format_few_shots_block(shots,labels).count('### Example ')!=3:raise RuntimeError('Expected exactly three examples')
   body={'model':MODEL,'messages':messages,'temperature':0.0,'max_tokens':a.max_tokens,'chat_template_kwargs':{'enable_thinking':False}}
   rq=dict(protocol_sha=protocol,row_sha=digest(d),request_sha=digest(body),request=body,labels=labels,retrieval=dict(classes=len(fragment.classes),datatypes=len(fragment.datatypes),properties=len(fragment.properties),triples=fragment.num_triples,seconds=time.monotonic()-t));write(reqp,rq)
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
   diag['nonempty_fragment']+=r['retrieval']['triples']>0
 os.replace(tmp,evaldir/'predictions.jsonl');m=agg.compute_metrics();report=dict(dataset=ds,n=len(chosen),population=len(pop),protocol_sha=protocol,metrics=m,alias_metrics=aa.compute_metrics(),demo_overlap=overlap,excluding_demo_ids=dict(n_docs=len(chosen)-overlap,metrics=ind.compute_metrics(),alias_metrics=ia.compute_metrics()),usage=dict(usage),diagnostics=dict(diag),retrieval_totals=dict(retrstats),api_cost_usd=0);write(evaldir/'metrics.json',report)
 print('GROWLRAG COMPLETE:',ds,json.dumps(m['micro']),'alias',json.dumps(report['alias_metrics']['micro']),'diagnostics',dict(diag),evaldir/'metrics.json',flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',default='all');p.add_argument('--sample',default='5');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--port',type=int,default=8001);p.add_argument('--max-tokens',type=int,default=4096);p.add_argument('--execute',action='store_true');p.add_argument('--reuse-only',action='store_true');a=p.parse_args()
 if a.workers<1 or a.batch<1 or not 1<=a.port<=65535 or a.max_tokens<1 or (a.sample!='all' and (not a.sample.isdecimal() or int(a.sample)<1)):p.error('Invalid numeric argument')
 datasets=['causalbank','maven_ere'] if a.datasets=='all' else a.datasets.split(',')
 if not datasets or len(set(datasets))!=len(datasets) or any(d not in SIZES for d in datasets):p.error('Invalid datasets')
 if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from repository root: '+str(ROOT))
 archive=verify();import yaml
 from ragtree.processing.orchestrators import relations_runner as runner
 from ragtree.processing.rag.strategies.growlrag_relations import GrowlRagRelationStrategy
 from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator
 cfg=yaml.safe_load(read(ARCH/'configs/default.yaml'))
 llm=runner._build_llm_config_from_yaml(cfg=cfg,sections=runner.RunnerLLMSections(llm_section='growlrag',prompt_section='growlrag',system_prompt_key='growlrag_docre'),backend_override='vllm',model_override=MODEL)
 models=api(a.port,'models');matches=[m for m in models.get('data',[]) if m.get('id')==MODEL]
 if len(matches)!=1:raise RuntimeError('Expected local Gemma FP8 model; got '+str(models)[:1000])
 server={k:matches[0].get(k) for k in ('id','root','parent','max_model_len')}
 if not isinstance(server['max_model_len'],int) or server['max_model_len']<=a.max_tokens:raise RuntimeError('Insufficient model context')
 print('LOCAL MODEL VERIFIED:',server,'no paid API',flush=True)
 out=ROOT/'results/kbs_gemma_local_v1/growlrag_3shot_repaired_v1'/f'out{a.max_tokens}';out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for ds in datasets:run_dataset(a,ds,cfg,llm,GrowlRagRelationStrategy,SubOntologyRetriever,runner,RelationEvalAggregator,archive,server,out)
if __name__=='__main__':main()
