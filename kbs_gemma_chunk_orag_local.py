#!/usr/bin/env python3
"""Gemma FP8, native Chunk-O-RAG, original notebook indices, explicit historical 3-shot.
Requires the existing kbs_supp_original archive. All generation uses loopback only.
"""
import argparse, collections, concurrent.futures, fcntl, hashlib, json, os, sys, threading, time
from pathlib import Path
from urllib import request
ROOT=Path(__file__).resolve().parent
ARCH=ROOT/'kbs_supp_original'
MODEL='RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic'
EMBED='BAAI/bge-m3'
# Notebook index directories, historical GPT-OSS explicit-shot log order.
DATA={
 'eventstoryline':(443,'all','all','owltime','5e35260c5c36',['EventStoryLine - 1_10ecbplus','EventStoryLine - 1_11ecbplus','EventStoryLine - 1_12ecbplus']),
 'fincausal':(967,'all','train.csv','fibocoreplus','ceb6e240dbb6',['FinCausal - a39155e8dec741b9','FinCausal - a39155e8dec741b9','FinCausal - e5f6f22cf77ec792']),
 'docred_causal':(998,'dev','dev','docredontology','36863800a0d8',['DocRED - 39e574424a501d33','DocRED - 00788364adf6ddea','DocRED - a5bb5cc725208e81']),
 'causalbank':(1080,'all','resulted_from','wordnet','05764d42922d',['CausalBank - e324949663db4295','CausalBank - 1888564a59facd05','CausalBank - cf8297eed0ceeb3d']),
 'maven_ere':(3516,'all','train','EventKG','5b25e82e8316',['MAVEN_ERE - 551c33b915b4eb70','MAVEN_ERE - 2002c29914e6d8b5','MAVEN_ERE - b9c7a237df1cee08'])}
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def fhash(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');os.replace(t,p)
def verify():
 m=load(ARCH/'SHA256_MANIFEST.json')
 if not isinstance(m,dict) or not m:raise RuntimeError('Unexpected source manifest')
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
def prep(ds,cfg,runner):
 n,typ,shottyp,onto,sha,ids=DATA[ds];raw=ROOT/cfg['datasets']['preprocessed'][ds]
 pop=[];shots=[];wanted=collections.Counter(ids);found=collections.defaultdict(list)
 with raw.open(encoding='utf8') as f:
  for i,line in enumerate(x for x in f if x.strip()):
   d=json.loads(line)
   if runner._doc_type_matches(d,typ):pop.append((i,d))
   id=did(d)
   if id in wanted and len(found[id])<wanted[id] and (shottyp=='all' or d.get('type')==shottyp) and isinstance(d.get('relations'),dict) and d['relations']:found[id].append(d)
 if len(pop)!=n or any(not did(d) or not isinstance(d.get('relations'),dict) for _,d in pop):raise RuntimeError(f'{ds}: invalid population {len(pop)}/{n}')
 for id in ids:
  if not found[id]:raise RuntimeError('Missing historical shot '+ds+' '+id)
  shots.append(found[id].pop(0))
 index=ROOT/f'data/indices/chunk_orag/{onto}/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha={sha}'
 index_hashes={p:fhash(index/p) for p in ('meta.json','chunks.jsonl','faiss.index','faiss.ids.json')}
 meta=load(index/'meta.json')
 if meta.get('embed_model')!=EMBED or meta.get('chunk_sizes')!=[512,128] or meta.get('leaf_level')!=1:raise RuntimeError('Historical index metadata mismatch '+ds)
 rel=runner._load_docred_rel_info(cfg) if ds=='docred_causal' else None
 if ds=='docred_causal' and not rel:raise RuntimeError('Missing DocRED schema')
 print(f'PREFLIGHT {ds}: {n} docs; 3 shots {ids}; index={index}; metadata verified (not original index content provenance)',flush=True)
 return raw,pop,shots,index,index_hashes,rel

def run(a,ds,ctx,llm,Strategy,Params,Retriever,runner,Agg,archive,server,out):
 raw,pop,shots,index,hashes,rel=ctx;shot_ids={did(d) for d in shots}
 chosen=pop if a.sample=='all' else [(i,d) for i,d in pop if did(d) not in shot_ids and d.get('entities') and any(d['relations'].values())][:int(a.sample)]
 if not chosen or (a.sample!='all' and len(chosen)!=int(a.sample)):raise RuntimeError('Insufficient eligible pilot rows '+ds)
 target=out/ds;target.mkdir(parents=True,exist_ok=True)
 ident=dict(archive_sha=archive,runner_sha=fhash(__file__),dataset=ds,input_sha=fhash(raw),population_sha=digest([(i,digest(d)) for i,d in pop]),population_size=len(pop),schema_sha=digest(rel),system_prompt_sha=digest(llm.system_prompt),model=MODEL,backend='local_vllm',port=a.port,server=server,temperature=0.0,max_tokens=a.max_tokens,thinking=False,shots=3,shot_ids=[did(d) for d in shots],shot_hashes=[digest(d) for d in shots],method='native Chunk-O-RAG',index=str(index.relative_to(ROOT)),index_sha=hashes,embed_model=EMBED,device='cpu',top_k=12,max_ctx_chars=6000,parser='native extraction and endpoint/PID normalization')
 print(f'{ds}: selected {len(chosen)}/{len(pop)}; top_k=12 max_ctx_chars=6000; {target}',flush=True)
 if not a.execute:return
 ip=target/'protocol.json'
 if ip.exists() and load(ip)!=ident:raise RuntimeError('Protocol mismatch '+str(ip))
 write(ip,ident);protocol=digest(ident)
 def rp(i,d):return target/'rows'/f'{i:06d}-{digest(d)[:24]}'/'record.json'
 def get(i,d):
  r=load(rp(i,d))
  if r['protocol_sha']!=protocol or r['row_sha']!=digest(d) or r['index']!=i or not isinstance(r['pred_relations'],dict):raise RuntimeError('Record identity mismatch')
  return r
 pending=[(i,d) for i,d in chosen if not rp(i,d).exists()];done=len(chosen)-len(pending)
 print(f'{ds}: cached={done} pending={len(pending)}',flush=True)
 retr=None
 if any(not (rp(i,d).parent/'request.json').exists() for i,d in pending):
  if a.reuse_only:raise RuntimeError('Missing cached request')
  retr=Retriever(index,embed_model=EMBED,device='cpu')
  if retr.index.ntotal!=len(retr.ids) or len(set(retr.ids))!=len(retr.ids) or not all(cid in retr._chunk_map for cid in retr.ids):raise RuntimeError('FAISS index/ID/chunk mismatch')
 params=Params(top_k=12,max_ctx_chars=6000);retr_lock=threading.Lock()
 class Adapter(Strategy):
  def _init_llm_client(self):return None
  def _call_llm(self,messages):raise RuntimeError('Unexpected direct call')
 def work(i,d):
  p=rp(i,d);s=Adapter(llm,retriever=retr,params=params)
  if p.exists():return get(i,d)
  labels=runner._determine_relation_types_for_doc(d,None)
  if rel is not None:labels=runner._augment_docred_relation_types(labels,rel)
  reqp=p.parent/'request.json';cp=p.parent/'call.json'
  if reqp.exists():
   rq=load(reqp)
   if rq['protocol_sha']!=protocol or rq['row_sha']!=digest(d) or rq['labels']!=labels or rq['request_sha']!=digest(rq['request']):raise RuntimeError('Request identity mismatch')
  else:
   t=time.monotonic();q=s._build_query(d)
   # Serialize native embedder calls for safety; generation remains parallel.
   with retr_lock:chunks=retr.retrieve(q,top_k=params.top_k)
   context=s._format_chunks(chunks);messages=s._build_extraction_messages(d,labels,ontology_chunk_ctx=context,few_shots=shots)
   if s._format_few_shots_block(shots,labels).count('### Example ')!=3:raise RuntimeError('Expected exactly three examples')
   body={'model':MODEL,'messages':messages,'temperature':0.0,'max_tokens':a.max_tokens,'chat_template_kwargs':{'enable_thinking':False}}
   rq=dict(protocol_sha=protocol,row_sha=digest(d),request_sha=digest(body),request=body,labels=labels,retrieval=dict(chunk_ids=[c.chunk_id for c in chunks],chunks=len(chunks),context_chars=len(context) if chunks else 0,seconds=time.monotonic()-t));write(reqp,rq)
  body=rq['request']
  if cp.exists():
   trace=load(cp)
   if trace['protocol_sha']!=protocol or trace['request_sha']!=rq['request_sha'] or trace['request']!=body:raise RuntimeError('Call identity mismatch')
  else:
   if a.reuse_only:raise RuntimeError('Missing cached response')
   t=time.monotonic();response=api(a.port,'chat/completions',body);choices=response.get('choices') or []
   if not choices or choices[0].get('error') or choices[0].get('finish_reason') in ('error','abort'):raise RuntimeError('Local model error '+str(response)[:500])
   trace=dict(protocol_sha=protocol,request_sha=rq['request_sha'],request=body,response=response,seconds=time.monotonic()-t);write(cp,trace)
  response=trace['response'];ch=response['choices'][0];answer=(ch.get('message') or {}).get('content') or ''
  if not isinstance(answer,str):raise RuntimeError('Invalid response content type')
  obj=s._extract_json_object(answer);valid=isinstance(obj,dict)
  pred=s._normalize_relation_dict(s._normalize_pred_endpoints_to_entity_ids(d,obj,labels,keep_debug=True),labels) if valid else {r:[] for r in labels}
  try:bare=isinstance(json.loads(answer),dict)
  except (ValueError,TypeError):bare=False
  r=dict(protocol_sha=protocol,row_sha=digest(d),index=i,document_id=did(d),pred_relations=pred,native_json_valid=valid,bare_json_valid=bare,finish_reason=ch.get('finish_reason'),usage=response.get('usage') or {},seconds=trace['seconds'],retrieval=rq['retrieval']);write(p,r);return r
 for pos in range(0,len(pending),a.batch):
  errors=[]
  with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
   fs={pool.submit(work,i,d):(i,did(d)) for i,d in pending[pos:pos+a.batch]}
   for f in concurrent.futures.as_completed(fs):
    try:f.result();done+=1
    except Exception as e:errors.append((fs[f],repr(e)))
  print(f'{ds}: cumulative {done}/{len(chosen)}; errors={len(errors)}',flush=True)
  if errors:write(target/'last_errors.json',errors);raise RuntimeError('Resume same command: '+repr(errors[:3]))
 agg=Agg(ignore_labels={'null'});ind=Agg(ignore_labels={'null'});diag=collections.Counter();usage=collections.Counter();overlap=0;evaldir=target/f'eval_{len(chosen)}';evaldir.mkdir(parents=True,exist_ok=True);tmp=evaldir/'predictions.tmp'
 with tmp.open('w',encoding='utf8') as f:
  for i,d in chosen:
   r=get(i,d);pred=r['pred_relations'];agg.update(gold_relations=d['relations'],pred_relations=pred);f.write(json.dumps(dict(d,pred_relations=pred),ensure_ascii=False)+'\n')
   if did(d) in shot_ids:overlap+=1
   else:ind.update(gold_relations=d['relations'],pred_relations=pred)
   diag['native_json_valid']+=r['native_json_valid'];diag['native_json_invalid']+=not r['native_json_valid'];diag['bare_json_valid']+=r['bare_json_valid'];diag['truncated']+=r['finish_reason']=='length';diag['nonempty_context']+=r['retrieval']['chunks']>0;diag['retrieved_chunks']+=r['retrieval']['chunks'];diag['context_chars']+=r['retrieval']['context_chars']
   for k,v in r['usage'].items():
    if isinstance(v,(int,float)):usage[k]+=v
 os.replace(tmp,evaldir/'predictions.jsonl');m=agg.compute_metrics();report=dict(dataset=ds,n=len(chosen),population=len(pop),protocol_sha=protocol,metrics=m,demo_overlap=overlap,excluding_demo_ids=dict(n_docs=len(chosen)-overlap,metrics=ind.compute_metrics()),usage=dict(usage),diagnostics=dict(diag),api_cost_usd=0);write(evaldir/'metrics.json',report)
 print('CHUNK_ORAG COMPLETE:',ds,json.dumps(m['micro']),'diagnostics',dict(diag),evaldir/'metrics.json',flush=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',default='all');p.add_argument('--sample',default='5');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--port',type=int,default=8001);p.add_argument('--max-tokens',type=int,default=4096);p.add_argument('--execute',action='store_true');p.add_argument('--reuse-only',action='store_true');a=p.parse_args()
 if a.workers<1 or a.batch<1 or not 1<=a.port<=65535 or a.max_tokens<1 or (a.sample!='all' and (not a.sample.isdecimal() or int(a.sample)<1)):p.error('Invalid numeric argument')
 ds=list(DATA) if a.datasets=='all' else a.datasets.split(',')
 if len(set(ds))!=len(ds) or any(d not in DATA for d in ds):p.error('Invalid datasets')
 if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from repository root '+str(ROOT))
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
 archive=verify();import yaml
 from ragtree.processing.orchestrators import relations_runner as runner
 from ragtree.processing.rag.strategies.chunk_orag_relations import ChunkORAGRelationStrategy,ChunkORAGParams
 from ragtree.ontologies.retrieval.chunk_orag_retriever import ChunkORAGRetriever
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator
 cfg=yaml.safe_load((ARCH/'configs/default.yaml').read_text());llm=runner._build_llm_config_from_yaml(cfg=cfg,sections=runner.RunnerLLMSections(llm_section='chunk_orag',prompt_section='chunk_orag',system_prompt_key='chunk_orag_docre'),backend_override='vllm',model_override=MODEL)
 models=api(a.port,'models');matches=[m for m in models.get('data',[]) if m.get('id')==MODEL]
 if len(matches)!=1:raise RuntimeError('Expected local Gemma FP8 model')
 server={k:matches[0].get(k) for k in ('id','root','parent','max_model_len')}
 if not isinstance(server['max_model_len'],int) or server['max_model_len']<=a.max_tokens:raise RuntimeError('Insufficient model context')
 print('LOCAL MODEL VERIFIED:',server,'no paid API',flush=True)
 out=ROOT/'results/kbs_gemma_local_v1/chunk_orag_3shot_native'/f'out{a.max_tokens}';out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  # Release preflight documents between datasets to bound CPU memory.
  for d in ds:prep(d,cfg,runner)
  for d in ds:run(a,d,prep(d,cfg,runner),llm,ChunkORAGRelationStrategy,ChunkORAGParams,ChunkORAGRetriever,runner,RelationEvalAggregator,archive,server,out)
if __name__=='__main__':main()
