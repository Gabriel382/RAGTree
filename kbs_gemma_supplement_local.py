#!/usr/bin/env python3
"""Gemma counterpart of the original controlled GPT-OSS supplementary benchmark.
Historical prompts, retrieval and scoring are intentionally retained. The local
Gemma main benchmark includes retrieval repairs that are NOT applied here.
Only localhost generation; separate checkpoints; same frozen GPT-OSS populations.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures as cf, copy, hashlib, importlib.util, json, os, random, re, statistics, sys, time
from pathlib import Path
from urllib import request
ROOT=Path(__file__).resolve().parent; ARCH=ROOT/'kbs_supp_original'
MODEL='RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic'
CHAT_TEMPLATE_KWARGS={'enable_thinking':False}
GPTOSS_ROOT='results/kbs_gptoss_supp_local_v1'
GEMMA_ROOT='results/kbs_gemma_supp_local_v1'
DS={ # ontology, exact notebook index suffix, KG source, limit, shot type
 'eventstoryline':('owltime','owltime/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=5e35260c5c36','full',10,'all',443),
 'fincausal':('fibocoreplus','fibocoreplus/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=ceb6e240dbb6','train.csv',None,'train.csv',967),
 'docred_causal':('docredontology','docredontology/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=36863800a0d8','train_annotated',None,'dev',998),
 'causalbank':('wordnetfull','wordnet/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=05764d42922d','resulted_from',None,'resulted_from',1080),
 'maven_ere':('EventKG','EventKG/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=5b25e82e8316','train',None,'train',3516)}
DEFAULT_DS='eventstoryline,docred_causal,maven_ere'
METHODS=('icl','ograg','chunk_orag','community_kgrag','arag'); REF={'icl':0,'ograg':6,'chunk_orag':12,'community_kgrag':3,'arag':0}
K={'ograg':(1,3,6),'chunk_orag':(1,5,12,20),'community_kgrag':(1,3,5,10)}
PROMPTS={'original':'','explicit':'\nReturn every supported directed relation using the supplied IDs and exact allowed keys. Do not invent unsupported relations.','recheck':'\nBefore returning the JSON, check that each pair is supported by the document and that its direction and relation label are correct. Return JSON only.'}

def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def fhash(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');os.replace(t,p)
def lockjson(p,x):
 if p.exists():
  if read(p)!=x:raise RuntimeError('Identity mismatch: '+str(p))
 else:write(p,x)
def rows(p):
 with Path(p).open(encoding='utf8') as f:return [json.loads(l) for l in f if l.strip()]
def did(d):return str(d.get('document_id') or d.get('id') or '')
def verify():
 m=read(ARCH/'SHA256_MANIFEST.json')
 for p,h in m.items():
  if fhash(ARCH/p)!=h:raise RuntimeError('Archive mismatch '+p)
 sys.path.insert(0,str(ARCH));import ragtree
 if not Path(ragtree.__file__).resolve().is_relative_to(ARCH):raise RuntimeError('Wrong source loaded')
 print('ORIGINAL SOURCE VERIFIED:',len(m),'files',flush=True);return sha(m)
def api(port,path,body=None):
 class NoRedirect(request.HTTPRedirectHandler):
  def redirect_request(self,*args,**kw):raise RuntimeError('Redirect refused')
 opener=request.build_opener(request.ProxyHandler({}),NoRedirect())
 req=request.Request(f'http://127.0.0.1:{port}/{path}',data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+os.getenv('VLLM_API_KEY','dummy')})
 with opener.open(req,timeout=900) as f:return json.load(f)
def count(port,msg):
 r=api(port,'tokenize',{'model':MODEL,'messages':msg,'add_generation_prompt':True,'chat_template_kwargs':CHAT_TEMPLATE_KWARGS});n=r.get('count')
 if not isinstance(n,int) or n<1:raise RuntimeError('Unexpected tokenize reply: '+str(r)[:300])
 return n

def alignment_key(d):return sha({k:d.get(k) for k in ('document_id','id','type','title','text','sentences','entities','relations')})
def prepare_population(repo,cfg,runner,ds,n):
 onto,idx,kt,lim,shottyp,expected=DS[ds];raw=repo/cfg['datasets']['preprocessed'][ds];linked=repo/f'data/preprocessed/{ds}_olink_llm_embedding_onto_{onto}.jsonl';kg=repo/f'data/kg/{ds}__types={kt}_skip=0_limit={lim}__kg.json'
 ttl=repo/cfg['ontology'][onto];index=repo/'data/indices/chunk_orag'/idx
 docs=rows(raw);ld=rows(linked);mp=collections.defaultdict(list)
 for d in ld:mp[alignment_key(d)].append(d)
 # Only evaluation rows and the exact three demonstration rows need ontology links.
 # Keep all raw rows for the historical KG source accounting below, including train.
 eval_type='dev' if ds=='docred_causal' else 'all'
 eval_indices={i for i,d in enumerate(docs) if runner._doc_type_matches(d,eval_type)}
 shot_indices=[i for i,d in enumerate(docs) if (shottyp=='all' or d.get('type')==shottyp) and d.get('relations')][:3]
 if len(eval_indices)!=expected:raise RuntimeError(f'{ds}: population {len(eval_indices)} != {expected}')
 if len(shot_indices)!=3:raise RuntimeError('Missing shots '+ds)
 required=eval_indices|set(shot_indices)
 full=[]
 for i,d in enumerate(docs):
  if i not in required:continue
  matches=mp[alignment_key(d)]
  if not matches or len({sha(x.get('ontology_links')) for x in matches})!=1:
   raise RuntimeError(f'{ds}: no unique linked required row {i}; type={d.get("type")!r}; id={did(d)!r}; evaluation={i in eval_indices}; demo={i in shot_indices}; matches={len(matches)}')
  v=copy.deepcopy(d);v['ontology_links']=matches[0].get('ontology_links');full.append((i,v))
 if len(required)!=len(docs):print(ds,'link audit:',len(required),'required rows;',len(docs)-len(required),'non-evaluation/non-demo rows not requiring links',flush=True)
 payload=read(kg);params=payload['params'];assert params=={'doc_types':kt,'skip':0,'limit':lim},params
 source=[d for d in docs if d.get('type')==kt];source=source[:lim] if lim is not None else source
 if len(source)!=payload['stats']['num_docs']:raise RuntimeError(f'{ds}: KG source count mismatch')
 source_ids={did(d) for d in source}
 # Explicit common 3-shot choice from historical source type; all means unrestricted.
 shots=[d for _,d in full if (shottyp=='all' or d.get('type')==shottyp) and d.get('relations')][:3]
 if len(shots)!=3:raise RuntimeError('Missing shots '+ds)
 shot_ids={did(d) for d in shots};pop=[(i,d) for i,d in full if runner._doc_type_matches(d,'dev' if ds=='docred_causal' else 'all')]
 if len(pop)!=expected:raise RuntimeError(f'{ds}: population {len(pop)} != {expected}')
 eligible=[(i,d) for i,d in pop if did(d) not in source_ids|shot_ids]
 # one row per document ID, choose deterministically before sample, avoid within-doc dependence
 eligible.sort(key=lambda t:sha([20261130,ds,t[0],did(t[1])]))
 uniq={}
 for i,d in eligible:uniq.setdefault(did(d),(i,d))
 selected=list(uniq.values())[:n]
 if len(selected)!=n:raise RuntimeError(f'{ds}: only {len(selected)} eligible unique documents')
 if any(not isinstance(d.get('ontology_links'),dict) for _,d in selected):raise RuntimeError('Missing ontology links '+ds)
 community=repo/'data/kg_community'/ds
 artifacts=[raw,linked,kg,ttl]+[index/x for x in ('meta.json','chunks.jsonl','faiss.index','faiss.ids.json')]+[community/x for x in ('meta.json','sentences.jsonl','communities/comm_to_sentences.jsonl','faiss.community.index','faiss.community.ids.json')]
 cm=read(community/'meta.json')
 # Historical index metadata has no source content hash; record all index hashes, not an asserted construction proof.
 if cm.get('kg_path') and Path(cm['kg_path']).name!=kg.name:raise RuntimeError('Community index KG path mismatch')
 ident={'dataset':ds,'population':len(pop),'eligible_unique':len(uniq),'KG_source_rows':len(source),'KG_source_overlap_excluded':sum(did(d) in source_ids for _,d in pop),'shot_ids':[did(d) for d in shots],'shot_hashes':[sha(d) for d in shots],'sample':[{'index':i,'document_id':did(d),'row_sha':sha(d)} for i,d in selected],'artifacts':{str(x.relative_to(repo)):fhash(x) for x in artifacts}}
 print(ds,'population',len(pop),'eligible unique',len(uniq),'selected',n,'KG-source rows',len(source),'shots',len(shots),flush=True)
 return selected,shots,ttl,index,kg,ident

def load_launcher():
 p=ARCH/'scripts/run_agentic_hybrid_relations.py';spec=importlib.util.spec_from_file_location('archived_hybrid_launcher_supp',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def make_strategies(cfg,runner,ds,ttl,index,kg):
 from ragtree.processing.rag.base_strategy import BaseRelationStrategy
 from ragtree.processing.rag.strategies.baseline_icl import ICLRelationStrategy
 from ragtree.processing.rag.strategies.ograg_relations import OGRagParams,OGRagRelationStrategy
 from ragtree.processing.rag.strategies.chunk_orag_relations import ChunkORAGParams,ChunkORAGRelationStrategy
 from ragtree.processing.rag.strategies.community_kgrag_relations import CommunityKGRAGRelationStrategy,CommunityKGRAGParams
 from ragtree.processing.rag.strategies.agentic_hybrid_relations import AgenticHybridParams,AgenticHybridRelationStrategy
 from ragtree.ontologies.retrieval.chunk_orag_retriever import ChunkORAGRetriever
 from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
 from ragtree.kg.community_kgrag.retriever import CommunityKGRetriever
 # No native LLM clients initialized. Only api() can perform inference.
 BaseRelationStrategy._init_llm_client=lambda self:None
 def llm(m,section=None,key=None):
  return runner._build_llm_config_from_yaml(cfg=cfg,sections=runner.RunnerLLMSections(llm_section=m,prompt_section=section or m,system_prompt_key=key or m+'_docre'),backend_override='vllm',model_override=MODEL)
 onto=DS[ds][0];s={}
 s['icl']=ICLRelationStrategy(llm('icl','baseline','causal_relations'))
 s['ograg']=OGRagRelationStrategy(llm('ograg'),params=OGRagParams(ontology_key=onto,ontology_ttl_path=ttl,top_k_entities=6,max_ontology_lines=200))
 s['chunk_orag']=ChunkORAGRelationStrategy(llm('chunk_orag'),retriever=ChunkORAGRetriever(index,embed_model='BAAI/bge-m3',device='cpu'),params=ChunkORAGParams(top_k=12,max_ctx_chars=8000))
 s['community_kgrag']=CommunityKGRAGRelationStrategy(llm('community_kgrag'),retriever=CommunityKGRetriever(kg.parent.parent/'kg_community'/ds,query_device='cpu',sentence_device='cpu'),params=CommunityKGRAGParams(top_communities=3,top_sentences=3,use_sentence_faiss=False,max_ctx_chars=3000))
 s['arag']=AgenticHybridRelationStrategy(llm('agentic_hybrid'),retriever=SubOntologyRetriever(ontology_key=onto,ttl_path=ttl,include_unrestricted_properties=True,max_properties=120,max_classes=200,pick='candidates'),ontology_key=onto,linking_method='llm_embedding',params=AgenticHybridParams())
 kgmap=load_launcher()._load_kg_doc_triples(kg)
 return s,kgmap

# Actual native prompt construction with explicitly instrumented retrieval blocks.
# Direct builders retain the strategy's native document/shot formatting and parser.
def build(m,s,d,labels,shots,k,kgmap):
 start=time.monotonic();details={}
 if m=='icl':msg=s._build_messages_with_icl(d,labels,few_shots=shots)
 elif m=='ograg':
  s.params.top_k_entities=k;ctx=s._build_ontology_context(d);details['linked_uris']=len(s._collect_linked_uris(d));msg=s._build_messages(d,labels,ontology_ctx=ctx,few_shots=shots)
 elif m=='chunk_orag':
  s.params.top_k=k;chunks=s.retriever.retrieve(s._build_query(d),top_k=k);details['retrieved_items']=len(chunks);msg=s._build_extraction_messages(d,labels,ontology_chunk_ctx=s._format_chunks(chunks),few_shots=shots)
 elif m=='community_kgrag':
  s.params.top_sentences=k;evidence=s.retriever.retrieve(s._build_query(d),top_communities=3,delta_percent=None,top_sentences=k,lambda_percent=None,use_sentence_faiss=False);ctx=s._format_evidence(evidence);pruned=s._prune_relation_types_for_prompt(d,labels,ctx);details.update(retrieved_items=len(evidence),prompt_relation_types=list(pruned));msg=s._build_messages(d,labels,evidence_ctx=ctx,prompt_relation_types=pruned,few_shots=shots)
 elif m=='arag':
  dd=dict(d,_kg_context={'triples':kgmap.get(did(d),[])});details['kg_triples']=len(dd['_kg_context']['triples']);msg=s._build_messages(dd,labels,few_shots=shots)
 else:raise ValueError(m)
 return {'messages':msg,'retrieval_and_prompt_seconds':time.monotonic()-start,'retrieval':details}

HEADERS={'ograg':['## Tool: Ontology grounding context'],'chunk_orag':['## Tool: Chunk-O-RAG ontology context (retrieved chunks)'],'community_kgrag':['## Tool: CommunityKG-RAG evidence sentences (retrieved from corpus via KG communities)'],'arag':['## Tool: Ontology context (GrOWL-style)','## Tool: KG context (BYOKG-style, local triples)'],'icl':[]}
def split_context(m,msg):
 text=msg[-1]['content'];headers=HEADERS[m]
 if not headers:return [],lambda parts:copy.deepcopy(msg)
 blocks=[];spans=[]
 for j,h in enumerate(headers):
  marker='\n'+h+'\n';start=text.index(marker)+len(marker);endmarker='\n\n'+(headers[j+1] if j+1<len(headers) else '## Output format')
  end=text.index(endmarker,start);blocks.append(text[start:end]);spans.append((start,end))
 def render(parts):
  out=copy.deepcopy(msg);t=text
  for (start,end),part in reversed(list(zip(spans,parts))):t=t[:start]+part+t[end:]
  out[-1]['content']=t;return out
 return blocks,render

def fit(m,msg,ceiling,token_count):
 blocks,render=split_context(m,msg);actual=token_count(msg);empty=token_count(render(['']*len(blocks))) if blocks else actual
 if empty>ceiling:raise RuntimeError(f'{m}: immutable document/shot/schema prompt {empty} exceeds ceiling {ceiling}')
 if actual<=ceiling:return msg,actual,empty,False
 # Preserve headers and non-retrieval text. Give multiple blocks proportional prefix retention.
 lo,hi=0,10000;best=render(['']*len(blocks));best_n=empty
 while lo<=hi:
  mid=(lo+hi)//2;candidate=render([b[:len(b)*mid//10000] for b in blocks]);n=token_count(candidate)
  if n<=ceiling:best,best_n=candidate,n;lo=mid+1
  else:hi=mid-1
 assert token_count(best)<=ceiling
 return best,best_n,empty,True

def conditions(stage):
 c=[]
 def add(st,m,k,cap=None,temp=0.0,seed=42,prompt='original'):
  c.append(dict(stage=st,method=m,k=k,extra_budget=cap,temperature=temp,seed=seed,prompt=prompt))
 stages=['k','budget','seeds','prompts'] if stage=='all' else [stage]
 for st in stages:
  if st=='k':
   for m,ks in K.items():
    for k in ks:add(st,m,k)
  elif st=='budget':
   for m in METHODS:
    for cap in (512,1024):add(st,m,REF[m],cap)
  elif st=='seeds':
   for m in METHODS:
    for seed in (42,43,44):add(st,m,REF[m],temp=0.2,seed=seed)
  elif st=='prompts':
   for m in METHODS:
    for p in PROMPTS:add(st,m,REF[m],prompt=p)
 return c

def parse(m,s,d,labels,answer,alias=False):
 if m=='icl':
  try:raw=json.loads(answer);ok=isinstance(raw,dict)
  except (ValueError,TypeError):raw=None;ok=False
  return s._parse_llm_output(answer,labels),raw,ok
 raw=s._extract_json_object(answer);ok=isinstance(raw,dict)
 if not ok:return {r:[] for r in labels},None,False
 obj=copy.deepcopy(raw)
 if alias:
  by=collections.defaultdict(list)
  for r in labels:
   if ' : ' in r:by[r.split(' : ',1)[0]].append(r)
  for key in list(obj):
   if key not in labels and re.fullmatch(r'P\d+',key) and len(by[key])==1 and isinstance(obj[key],list):
    canonical=by[key][0];existing=obj.get(canonical,[]);obj[canonical]=(existing if isinstance(existing,list) else [])+obj.pop(key)
 if m in ('ograg','chunk_orag'):
  obj=s._normalize_pred_endpoints_to_entity_ids(d,obj,labels,keep_debug=True)
 elif m=='community_kgrag':
  try:obj=s._normalize_pred_endpoints_to_entity_ids(d,obj,labels,keep_debug=True)
  except Exception:pass # native behavior
 return s._normalize_relation_dict(obj,labels),raw,ok

def bootstrap(a,b=None,seed=913,replicates=2000):
 if not a or b is not None and len(a)!=len(b):raise ValueError('Unpaired sample')
 def f(arr,idx):
  tp,fp,fn=(sum(arr[i][j] for i in idx) for j in range(3));return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
 rng=random.Random(seed);n=len(a);vals=[];observed=f(a,range(n))-(f(b,range(n)) if b is not None else 0)
 for _ in range(replicates):
  ids=[rng.randrange(n) for _ in range(n)];vals.append(f(a,ids)-(f(b,ids) if b is not None else 0))
 vals.sort();return {'estimate':observed,'ci95':[vals[int(.025*replicates)],vals[min(replicates-1,int(.975*replicates))]],'replicates':replicates,'unit':'unique document','method':'paired percentile bootstrap' if b is not None else 'percentile bootstrap'}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['all','k','budget','seeds','prompts'],default='all');p.add_argument('--datasets',default=DEFAULT_DS);p.add_argument('--sample',type=int,default=100);p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--port',type=int,default=8001);p.add_argument('--output-tokens',type=int,default=4096);p.add_argument('--execute',action='store_true');a=p.parse_args()
 if min(a.sample,a.workers,a.batch,a.output_tokens)<1:p.error('Positive sizes required')
 datasets=list(DS) if a.datasets=='all' else a.datasets.split(',');assert len(set(datasets))==len(datasets) and all(d in DS for d in datasets)
 # Offline embeddings: never download an unrecorded embedding model.
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false';os.environ.setdefault('OMP_NUM_THREADS','4')
 archive=verify();import yaml,fcntl
 from ragtree.processing.orchestrators import relations_runner as runner
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator,relations_to_triples
 from ragtree.ontologies.retrieval.subontology import OntologyGraphCache
 cfg=yaml.safe_load((ARCH/'configs/default.yaml').read_text());repo=Path.cwd();out=repo/GEMMA_ROOT/f'n{a.sample}_out{a.output_tokens}';out.mkdir(parents=True,exist_ok=True)
 cc=conditions(a.stage);print('DESIGN:',len(cc),'conditions per dataset;',len(cc)*a.sample*len(datasets),'document-condition slots before deduplication; no paid API',flush=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  # Audit all selected dataset artifacts before first inference. Verify that
  # the historical source archive and population are identical for the full
  # replication. A small standalone pilot may have no matching GPT-OSS run.
  gpt_root=repo/GPTOSS_ROOT/f'n{a.sample}_out4096'
  old_protocol=gpt_root/'protocol.json'
  if old_protocol.exists():
   old=read(old_protocol)
   if old.get('archive')!=archive:raise RuntimeError('GPT-OSS archive hash mismatch: '+str(old_protocol))
  elif a.sample in (50,100):raise RuntimeError('Missing historical GPT-OSS protocol: '+str(old_protocol))
  print('REPLICATION: historical retrieval and parsers, not repaired Gemma main methods',flush=True)
  for ds in datasets:
   sel,shots,ttl,index,kg,ident=prepare_population(repo,cfg,runner,ds,a.sample)
   old_population=gpt_root/ds/'population.json'
   if old_population.exists():
    if read(old_population)!=ident:raise RuntimeError('Historical GPT-OSS population/artifact mismatch: '+str(old_population))
    print(ds,'GPT-OSS POPULATION AND ARTIFACTS: MATCH',flush=True)
   elif a.sample in (50,100):raise RuntimeError('Missing historical GPT-OSS population: '+str(old_population))
   else:print(ds,'pilot: no historical population manifest at this sample size',flush=True)
   lockjson(out/ds/'population.json',ident)
  if not a.execute:print('PREFLIGHT PASS. No model calls.');return
  model=[x for x in api(a.port,'v1/models').get('data',[]) if x.get('id')==MODEL];assert len(model)==1,'Local model missing'
  server={k:model[0].get(k) for k in ('id','root','parent','max_model_len')};limit=server['max_model_len'];assert isinstance(limit,int) and limit>a.output_tokens
  print('LOCAL GEMMA VERIFIED:',server,'thinking disabled; no paid API',flush=True)
  # Confirm tokenizer accepts chat messages, not estimated characters.
  count(a.port,[{'role':'user','content':'test'}]);protocol=dict(archive=archive,runner=fhash(__file__),model=server,output_tokens=a.output_tokens,chat_template_kwargs=CHAT_TEMPLATE_KWARGS,transport='localhost',retrieval_protocol='historical GPT-OSS supplementary; no main-benchmark repairs',schema='historical gold-key schema; DocRED augmented for all controlled variants',seed_sampling_temperature=0.2)
  lockjson(out/'protocol.json',protocol);hard_cap=limit-a.output_tokens
  for ds in datasets:
   sel,shots,ttl,index,kg,ident=prepare_population(repo,cfg,runner,ds,a.sample);dout=out/ds;s,kgmap=make_strategies(cfg,runner,ds,ttl,index,kg);relinfo=runner._load_docred_rel_info(cfg) if ds=='docred_causal' else None
   if ds=='docred_causal' and not relinfo:raise RuntimeError('Missing DocRED rel_info')
   labels={i:runner._determine_relation_types_for_doc(d,cli_relation_types=None) for i,d in sel}
   if relinfo:labels={i:runner._augment_docred_relation_types(l,relinfo) for i,l in labels.items()}
   tc_cache={}
   def tc(msg):
    h=sha(msg)
    if h not in tc_cache:tc_cache[h]=count(a.port,msg)
    return tc_cache[h]
   bases={};needed={(c['method'],c['k']) for c in cc}|{(m,REF[m]) for m in METHODS}
   print(ds,'Preparing frozen native retrieval and prompts',flush=True)
   for j,(i,d) in enumerate(sel):
    for m,k in sorted(needed):
     path=dout/'prepared'/f'{i:06d}-{sha(d)[:16]}'/f'{m}_k{k}.json';identity=dict(protocol_sha=sha(protocol),population_sha=sha(ident),row_sha=sha(d),method=m,k=k,labels=labels[i]);
     if path.exists():
      obj=read(path)
      if obj['identity']!=identity:raise RuntimeError('Prepared mismatch '+str(path))
     else:
      obj=dict(identity=identity,**build(m,s[m],d,labels[i],shots,k,kgmap));write(path,obj)
     bases[i,m,k]=obj
    if (j+1)%10==0 or j+1==len(sel):print(ds,'prepared',j+1,'/',len(sel),flush=True)
   # For each doc, shared total prompt ceiling: largest no-retrieval native prompt + extra allowance.
   empty_max={}
   for i,d in sel:
    vals=[]
    for m in METHODS:
     msg=bases[i,m,REF[m]]['messages'];blocks,render=split_context(m,msg);vals.append(tc(render(['']*len(blocks))))
    empty_max[i]=max(vals)
   jobs=[];skips=[]
   for c in cc:
    tag=f"{c['stage']}/{c['method']}_k{c['k']}_b{c['extra_budget']}_t{c['temperature']}_s{c['seed']}_{c['prompt']}"
    folder=dout/'conditions'/tag;lockjson(folder/'condition.json',c)
    for i,d in sel:
     rowpath=folder/'rows'/f'{i:06d}-{sha(d)[:16]}.json';base=bases[i,c['method'],c['k']];msg=copy.deepcopy(base['messages']);msg[0]['content']+=PROMPTS[c['prompt']]
     ceiling=min(hard_cap,empty_max[i]+c['extra_budget']) if c['extra_budget'] is not None else hard_cap
     try:msg,nt,empty,trim=fit(c['method'],msg,ceiling,tc)
     except RuntimeError as e:
      skips.append(dict(condition=tag,index=i,reason=str(e)));continue
     body={'model':MODEL,'messages':msg,'temperature':c['temperature'],'seed':c['seed'],'max_tokens':a.output_tokens,'chat_template_kwargs':CHAT_TEMPLATE_KWARGS,'stream':False}
     key=sha([protocol,body]);meta=dict(row_sha=sha(d),index=i,condition=c,request_sha=key,prompt_tokens_preflight=nt,no_retrieval_tokens=empty,ceiling=ceiling,trimmed_retrieval=trim,retrieval=base['retrieval'],retrieval_and_prompt_seconds=base['retrieval_and_prompt_seconds'])
     jobs.append((rowpath,key,body,meta,d,labels[i]))
   write(dout/f'skips_{a.stage}.json',skips)
   if skips:raise RuntimeError(f'{ds}: {len(skips)} context-incompatible slots; no calls for this dataset. See skips report; reduce output cap or increase server context, not document truncation.')
   unique={}
   for path,key,body,*_ in jobs:unique[key]=body
   cache=dout/'responses';pending=[]
   for key,body in unique.items():
    path=cache/(key+'.json')
    if path.exists():
     obj=read(path)
     if obj['body']!=body or obj['request_sha']!=key or obj.get('response_sha')!=sha(obj['response']):raise RuntimeError('Response checkpoint mismatch')
    else:pending.append((key,body))
   print(ds,'slots',len(jobs),'unique requests',len(unique),'cached',len(unique)-len(pending),'pending',len(pending),flush=True)
   def infer(item):
    key,body=item;start=time.monotonic();resp=api(a.port,'v1/chat/completions',body)
    if not resp.get('choices') or resp.get('error') or resp['choices'][0].get('finish_reason')=='error':raise RuntimeError('Invalid response '+str(resp)[:300])
    if resp.get('model')!=MODEL:raise RuntimeError('Unexpected response model: '+str(resp.get('model')))
    if not isinstance(resp.get('usage',{}).get('prompt_tokens'),int):raise RuntimeError('Missing response prompt token count')
    obj=dict(request_sha=key,body=body,response=resp,response_sha=sha(resp),elapsed_seconds=time.monotonic()-start);write(cache/(key+'.json'),obj);return key
   for start in range(0,len(pending),a.batch):
    errors=[]
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
     fs={pool.submit(infer,item):item[0] for item in pending[start:start+a.batch]}
     for f in cf.as_completed(fs):
      try:f.result()
      except Exception as e:errors.append({'key':fs[f],'error':repr(e)})
    if errors:write(dout/'last_errors.json',errors);raise RuntimeError(f'{ds}: {len(errors)} inference errors; saved successful responses; resume after diagnosis')
    print(ds,'saved',min(start+a.batch,len(pending)),'/',len(pending),flush=True)
   groups=collections.defaultdict(list)
   for path,key,body,meta,d,ls in jobs:
    obj=read(cache/(key+'.json'));r=obj['response'];ch=r['choices'][0];actual=r.get('usage',{}).get('prompt_tokens');
    if actual is not None and actual>meta['ceiling']:raise RuntimeError('Server prompt count exceeded checked ceiling; tokenizer template mismatch')
    answer=(ch.get('message') or {}).get('content') or '';m=meta['condition']['method'];strict,raw,ok=parse(m,s[m],d,ls,answer);alias,_,_=parse(m,s[m],d,ls,answer,alias=ds=='docred_causal');g=relations_to_triples(d['relations'],ignore_labels={'null'});pr=relations_to_triples(alias,ignore_labels={'null'});rp=relations_to_triples(raw or {},ignore_labels={'null'})
    rec=dict(meta,document_id=did(d),gold=d['relations'],pred_relations=alias,pred_relations_native=strict,parse_ok=ok,outer_json_fence=bool(re.fullmatch(r'\s*```(?:json)?\s*.*?\s*```\s*',answer,flags=re.I|re.S)),empty_content=not answer,finish_reason=ch.get('finish_reason'),usage=r.get('usage',{}),elapsed_seconds=obj['elapsed_seconds'],raw_pairs=len(rp),raw_exact_gold=len(g&rp),final_pairs=len(pr),final_exact_gold=len(g&pr),counts=[len(g&pr),len(pr-g),len(g-pr)])
    write(path,rec);groups[str(path.parent.parent)].append(rec)
   reports=[]
   for folder,rr in groups.items():
    rr.sort(key=lambda x:x['index']);agg=RelationEvalAggregator(ignore_labels={'null'});native=RelationEvalAggregator(ignore_labels={'null'})
    for x in rr:
     agg.update(gold_relations=x['gold'],pred_relations=x['pred_relations']);native.update(gold_relations=x['gold'],pred_relations=x['pred_relations_native'])
    counts=[x['counts'] for x in rr];report=dict(condition=rr[0]['condition'],n=len(rr),metrics=agg.compute_metrics(),native_metrics=native.compute_metrics(),bootstrap=bootstrap(counts),indices=[x['index'] for x in rr],counts=counts,parse_failures=sum(not x['parse_ok'] for x in rr),outer_json_fences=sum(x['outer_json_fence'] for x in rr),empty=sum(x['empty_content'] for x in rr),length=sum(x['finish_reason']=='length' for x in rr),retrieval_trimmed=sum(x['trimmed_retrieval'] for x in rr),input_tokens=sum(x['usage'].get('prompt_tokens') or x['prompt_tokens_preflight'] for x in rr),output_tokens=sum(x['usage'].get('completion_tokens') or 0 for x in rr),retrieval_seconds=sum(x['retrieval_and_prompt_seconds'] for x in rr),inference_seconds_sum=sum(x['elapsed_seconds'] for x in rr));write(Path(folder)/'metrics.json',report);reports.append(report);print(ds,report['condition'],'F1',round(100*report['metrics']['micro']['f1'],4),flush=True)
   # Pair each condition against its prespecified same-method reference when available.
   comparisons=[]
   for r in reports:
    c=r['condition'];ref=dict(c)
    if c['stage']=='k':ref['k']=REF[c['method']]
    elif c['stage']=='budget':ref['extra_budget']=1024
    elif c['stage']=='seeds':ref['seed']=42
    else:ref['prompt']='original'
    b=next((x for x in reports if x['condition']==ref),None)
    if b and b is not r:
     assert b['indices']==r['indices'];comparisons.append(dict(condition=c,reference=ref,delta=bootstrap(r['counts'],b['counts'])))
   # Matched-budget cross-family comparisons against ICL on each common cap.
   for r in reports:
    c=r['condition']
    if c['stage']=='budget' and c['method']!='icl':
     ref=dict(c,method='icl',k=0);b=next((x for x in reports if x['condition']==ref),None)
     if b:
      assert b['indices']==r['indices'];comparisons.append(dict(condition=c,reference=ref,delta=bootstrap(r['counts'],b['counts'])))
   variability=[]
   for st in ('seeds','prompts'):
    for m in METHODS:
     rs=[x for x in reports if x['condition']['stage']==st and x['condition']['method']==m]
     if len(rs)>1:
      vals=[x['metrics']['micro']['f1'] for x in rs];variability.append(dict(stage=st,method=m,n=len(vals),mean_f1=statistics.mean(vals),sample_sd_f1=statistics.stdev(vals),min_f1=min(vals),max_f1=max(vals)))
   write(dout/f'summary_{a.stage}.json',dict(reports=reports,paired_deltas=comparisons,variability=variability,actual_unique_requests=len(unique),new_requests=len(pending),warning='Exploratory paired CIs; not multiplicity-corrected significance claims. Runtime sums are not parallel wall-clock. Historical retrieval and parser retained for cross-model replication; differs from repaired Gemma main methods.'))
   del s,kgmap,bases,tc_cache;OntologyGraphCache._cache.clear()
 print('COMPLETE:',out,flush=True)
if __name__=='__main__':main()
