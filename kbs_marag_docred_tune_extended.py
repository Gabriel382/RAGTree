#!/usr/bin/env python3
"""MARAG DocRED: original archived graph + explicitly declared parameter/alias variants."""
from __future__ import annotations
import argparse, copy, hashlib, http.client, importlib.util, json, os, re, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import request, error
import threading

ROOT=Path(__file__).resolve().parent
ARCH=ROOT/'kbs_marag_original'
MODEL='openai/gpt-oss-20b'
# token cap, gap critic, verifier, short-code normalization, web/wiki
VARIANTS={
 'original_1024':(1024,True,True,False,True),
 'tokens4096_strict':(4096,True,True,False,True),
 'tokens4096_alias':(4096,True,True,True,True),
 'tokens4096_alias_noverify':(4096,True,False,True,True),
 'tokens4096_alias_nogap':(4096,False,True,True,True),
 'tokens8192_alias':(8192,True,True,True,True),
 'tokens8192_alias_noverify':(8192,True,False,True,True),
 'tokens4096_alias_noweb':(4096,True,True,True,False),
}
LEGACY_VARIANTS = dict(VARIANTS)
VARIANTS.update({
 'tokens8192_alias_noweb': (8192,True,True,True,False),
 'tokens16384_alias': (16384,True,True,True,True),
 'tokens16384_alias_noweb': (16384,True,True,True,False),
 'tokens16384_alias_noverify_noweb': (16384,True,False,True,False),
 'tokens32768_alias_noweb': (32768,True,True,True,False),
})
LEGACY_RUNNER_SHA256 = ['43bbbf5859cfa35db3d7598b047a170dbe2aebbbf02de363bb891f78dbea37ee', 'a0c701235b913bf4a833491ab01dc313388116a053f89c6d1f0de5d76c60b229']

def canon(o): return json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def sha(o): return hashlib.sha256(o if isinstance(o,bytes) else canon(o).encode()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(t,p)
def did(d):return str(d.get('document_id') or d.get('id') or '')
def rid(d):return sha(d)[:24]
def rows(p):
 with Path(p).open(encoding='utf8') as f:return [json.loads(s) for s in f if s.strip()]
def normalize_aliases(obj,labels):
 if not isinstance(obj,dict):return obj,0
 aliases={}
 for label in labels:
  m=re.fullmatch(r'(P\d+)\s*:\s*.+',label)
  if m:aliases.setdefault(m[1],[]).append(label)
 out={};n=0
 for k,v in obj.items():
  key=k
  if k not in labels and len(aliases.get(k,[]))==1:key=aliases[k][0];n+=1
  if key in out and isinstance(out[key],list) and isinstance(v,list):out[key].extend(v)
  elif key not in out:out[key]=copy.deepcopy(v)
 return out,n

def verify():
 mf=read(ARCH/'SHA256_MANIFEST.json')['files']
 for p,h in mf.items():
  if not (ARCH/p).is_file() or sha((ARCH/p).read_bytes())!=h:raise RuntimeError('Archive mismatch: '+p)
 sys.path.insert(0,str(ARCH))
 import ragtree
 if not Path(ragtree.__file__).resolve().is_relative_to(ARCH):raise RuntimeError('Imported installed source, not archive')
 print(f'ORIGINAL SOURCE VERIFIED: {len(mf)} files',flush=True)
 return sha(mf)

def post(body,key):
 for i in range(5):
  req=request.Request('https://openrouter.ai/api/v1/chat/completions',data=canon(body).encode(),method='POST',headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','X-Title':'RAGTree MARAG DocRED tuning'})
  try:
   with request.urlopen(req,timeout=180) as resp:data=json.load(resp)
   if not data.get('choices'):raise RuntimeError('No choices: '+str(data)[:500])
   return data
  except error.HTTPError as e:
   if e.code not in (408,429,500,502,503,504) or i==4:raise RuntimeError(f'HTTP {e.code}: {e.read(1000)!r}') from e
  except (OSError,http.client.IncompleteRead,TimeoutError,json.JSONDecodeError):
   if i==4:raise
  time.sleep(min(30,2**(i+1)))
 raise RuntimeError('retry loop exhausted')

def metrics(pop,records,Aggregator):
 ag=Aggregator(ignore_labels={'null'}); counts=Counter();usage=Counter()
 for d,rec in zip(pop,records):
  ag.update(gold_relations=d['relations'],pred_relations=rec['pred_relations'])
  counts.update(rec['diagnostics']);usage.update(rec['usage'])
 tp,fp,fn=ag.total_tp,ag.total_fp,ag.total_fn
 return dict(n_docs=len(pop),tp=tp,fp=fp,fn=fn,precision=100*tp/(tp+fp) if tp+fp else 0,recall=100*tp/(tp+fn) if tp+fn else 0,f1=200*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,diagnostics=dict(counts),usage=dict(usage))

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',choices=['tune','holdout','full'],default='tune');p.add_argument('--sample',default='20');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--execute',action='store_true')
 p.add_argument('--shortlist',help='Optional comma-separated configuration names for tuning. The 80-document run locks the winner among these names only. Default: all 13.');a=p.parse_args()
 if a.workers<1 or a.batch<1: p.error('positive workers/batch required')
 if a.stage!='tune' and a.sample!='all':p.error('holdout/full require --sample all')
 if a.shortlist and a.stage!='tune':p.error('--shortlist applies only to tuning')
 archive_hash=verify()
 import yaml
 from ragtree.processing.rag.strategies.marag_relations import MARagRelationStrategy,MARAGParams,StateGraph
 from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator
 from ragtree.evaluation.relations.runner import evaluate_relations
 if StateGraph is None:raise RuntimeError('Install langgraph in the existing venv before running MARAG')
 spec=importlib.util.spec_from_file_location('original_marag_launcher',ARCH/'scripts/run_marag_relations.py');launcher=importlib.util.module_from_spec(spec);sys.modules[spec.name]=launcher;spec.loader.exec_module(launcher)
 cfg=yaml.safe_load((ARCH/'configs/default.yaml').read_text());repo=Path.cwd();base=repo/'results/kbs_provider_ab/marag_docred_tuning_v1'
 data=repo/cfg['datasets']['preprocessed']['docred_causal'];links=repo/'data/preprocessed/docred_causal_olink_llm_embedding_onto_docredontology.jsonl';kg=repo/'data/kg/docred_causal__types=train_annotated_skip=0_limit=None__kg.json';ttl=repo/cfg['ontology']['docredontology']
 for x in (data,links,kg,ttl):
  if not x.is_file():raise RuntimeError('Missing historical artifact: '+str(x))
 docs=rows(data);dev=[d for d in docs if d.get('type')=='dev'];assert len(dev)==998, f'Expected 998 dev records, got {len(dev)}'
 if len({did(d) for d in dev})!=998 or any(not did(d) for d in dev):raise RuntimeError('Dev IDs not unique/nonempty; cannot safely split')
 if any(not isinstance(d.get('relations'),dict) for d in dev):raise RuntimeError('Unexpected relation schema')
 shots=launcher._collect_few_shots(data,shot_type='dev',shot_num=3,shot_doc_types='all',shot_skip=0,shot_limit=None)
 assert len(shots)==3 and len({did(d) for d in shots})==3
 demo_ids={did(d) for d in shots};eligible=[d for d in dev if did(d) not in demo_ids];ordered=sorted(eligible,key=lambda d:sha(['marag-docred-tune-v1',42,did(d)]));tune=ordered[:80];hold=ordered[80:]
 # Historical artifact loader is used without converting the corpus graph into per-doc gold.
 linksmap=launcher._load_ontology_links_map(links);kgmap=launcher._load_kg_doc_triples(kg)
 retriever=SubOntologyRetriever(ontology_key='docredontology',ttl_path=ttl,include_unrestricted_properties=True,max_properties=None,max_classes=None,pick='candidates')
 llmc,_=launcher._build_llm_config(cfg,llm_section='marag',backend_override='openrouter',model_override=MODEL)
 class Adapter(MARagRelationStrategy):
  def _init_llm_client(self):return None # original strategy uses its own _call_llm; transport replaced below
  def _extract_json_object(self,text):
   obj=super()._extract_json_object(text)
   if hasattr(self,'diag'):
    self.diag['parse_failed']+=obj is None
    if self.alias:
     obj,n=normalize_aliases(obj,self.labels);self.diag['mapped_alias_keys']+=n
   return obj
  def _call_llm(self,messages):
   body=dict(model=MODEL,messages=messages,temperature=0.0,max_tokens=self.tokens,provider={'order':['coreweave','deepinfra'],'allow_fallbacks':True})
   # Exact-request caching scoped to the document and frozen contexts.
   h=sha(body);f=base/'calls'/self.rowid/(h+'.json')
   if f.exists():
    item=read(f)
    if item['request']!=body:raise RuntimeError('Call cache mismatch')
    self.diag['cached_calls']+=1
   else:
    item={'request':body,'response':post(body,api_key)};write(f,item);self.diag['new_calls']+=1
   data=item['response'];choice=data['choices'][0];msg=choice.get('message') or {};answer=msg.get('content')
   # Match archived content/reasoning fallback (rather than inventing JSON repair).
   if isinstance(answer,list):answer='\n'.join(str(x.get('text','')) if isinstance(x,dict) else str(x) for x in answer)
   if answer is None:answer=msg.get('reasoning') or choice.get('text') or (choice.get('delta') or {}).get('content')
   if answer is None:raise RuntimeError('No usable model text in response')
   self.diag['llm_calls']+=1;self.diag['truncated_calls']+=choice.get('finish_reason')=='length';self.diag['empty_calls']+=not bool(str(answer).strip())
   for k,v in (data.get('usage') or {}).items():
    if k in ('prompt_tokens','completion_tokens','total_tokens','cost') and isinstance(v,(int,float)):self.usage[k]+=v
   self.trace.append({'request_hash':h,'finish_reason':choice.get('finish_reason'),'raw_answer':str(answer),'response_path':str(f)})
   return str(answer)
  def _ontology_context(self,doc):return self.contexts['ontology']
  def _kg_context(self,doc):return self.contexts['kg']
  def _web_context(self,doc):return self.contexts['web'] if self.params.enable_web else '(web disabled)'
  def _wikidata_context(self,doc):return self.contexts['wikidata'] if self.params.enable_wikidata else '(wikidata disabled)'
 def make(params):return Adapter(copy.copy(llmc),params=params,subontology_retriever=retriever,linking_method='llm_embedding',ontology_links_by_docid=linksmap,kg_triples_by_docid=kgmap)
 probe=make(MARAGParams(enable_web=True,enable_wikidata=True,max_llm_calls=10));kg_hits=sum(bool(probe._resolve_doc_kg_triples(d)) for d in dev);onto_hits=sum(probe._resolve_doc_ontology_links(d) is not None for d in dev)
 identity={'archive':archive_hash,'script':sha(Path(__file__).read_bytes()),'artifacts':{str(x.relative_to(repo)):sha(x.read_bytes()) for x in (data,links,kg,ttl)},'model':MODEL,'variants':{k:list(v) for k,v in VARIANTS.items()},'shot_ids':sorted(demo_ids),'tune_ids':[did(d) for d in tune],'holdout_ids':[did(d) for d in hold],'kg_context_docs':kg_hits,'ontology_link_docs':onto_hits,'kg_map_keys_count':len(kgmap),'schema':'historical per-doc gold relation keys','route':'preferred coreweave/deepinfra fallback','temperature':0.0}
 identity_path=base/'protocol.json'
 migration=None
 if identity_path.exists():
  previous=read(identity_path)
  if previous!=identity:
   # A narrowly scoped upgrade: only the exact known patched v1 script and its 8 settings.
   # All input fingerprints, splits, route, schema and retrieval metadata must still match.
   expected_old=dict(identity,variants={k:list(v) for k,v in LEGACY_VARIANTS.items()})
   expected_old['script']=previous.get('script')
   if previous.get('script') not in LEGACY_RUNNER_SHA256 or previous!=expected_old:
    raise RuntimeError('Protocol mismatch: old script or non-variant experiment identity differs; no migration performed')
   if (base/'selected.json').exists():raise RuntimeError('Prior winner locked; refusing to expand the search after lock')
   backup=base/'protocol_before_extension.json'
   if backup.exists() and read(backup)!=previous:raise RuntimeError('Previous protocol backup mismatch')
   migration=previous
   print('EXTENSION MIGRATION VERIFIED: original 8 configurations, exact source hash, input hashes and splits unchanged; 5 new configurations only.',flush=True)
 else:
  print('No existing protocol: starting a fresh campaign.',flush=True)
 print(f'DocRED: {len(dev)} dev; historical three shots={sorted(demo_ids)}; tune={len(tune)}, untouched holdout={len(hold)}',flush=True)
 print(f'Historical KG loader returned {len(kgmap)} keys; usable per-document KG context={kg_hits}/998; ontology links={onto_hits}/998',flush=True)
 print('Original max_llm_calls=10, but topology has at most 3 calls; original max_tokens=1024. Gold-derived schema retained.',flush=True)
 print('Variants: '+canon(VARIANTS),flush=True)
 lockpath=base/'selected.json'
 if a.stage=='tune':
  if lockpath.exists():raise RuntimeError('Winner already locked; do not tune again on this experiment')
  n=len(tune) if a.sample=='all' else int(a.sample)
  if not 1<=n<=len(tune):p.error('tune sample must be 1..80 or all')
  pop=tune[:n];variants=list(VARIANTS) if not a.shortlist else list(dict.fromkeys(x.strip() for x in a.shortlist.split(',') if x.strip()))
  if not variants or any(x not in VARIANTS for x in variants):p.error('Unknown or empty shortlist; use the printed variant names')
 else:
  if not lockpath.exists():raise RuntimeError('Run complete tuning with --stage tune --sample all first')
  lock=read(lockpath)
  if lock['protocol_sha']!=sha(identity):raise RuntimeError('Winner protocol mismatch')
  variants=[lock['winner']];pop=hold if a.stage=='holdout' else dev
 print(f'Stage={a.stage} docs={len(pop)} variants={len(variants)} execute={a.execute}',flush=True)
 if not a.execute:return
 api_key=os.environ.get('OPENROUTER_API_KEY')
 if not api_key:raise RuntimeError('OPENROUTER_API_KEY missing')
 if migration is not None:
  write(base/'protocol_before_extension.json',migration)
 write(identity_path,identity)
 # Original retrieval called once per document and then frozen, so all variants see the same external context.
 # Separate per-thread retriever instances are unnecessary for read-only rdflib use, but serialize retrieval to avoid unsafe shared internals.
 onto_lock=threading.Lock()
 def contexts(d,strat):
  f=base/'contexts'/(rid(d)+'.json')
  if f.exists():return read(f)
  with onto_lock:onto=MARagRelationStrategy._ontology_context(strat,d)
  obj={'ontology':onto,'kg':MARagRelationStrategy._kg_context(strat,d),'web':MARagRelationStrategy._web_context(strat,d),'wikidata':MARagRelationStrategy._wikidata_context(strat,d)}
  write(f,obj);return obj
 def work(d,name):
  f=base/'variants'/name/'records'/(rid(d)+'.json')
  if f.exists():
   r=read(f)
   if r['row_hash']!=rid(d) or r['variant']!=name:raise RuntimeError('Record mismatch')
   return r
  tokens,gap,ver,alias,web=VARIANTS[name]
  # All contexts fetched with historical tools on, then tool-off variant omits web/wiki at prompt time.
  s=make(MARAGParams(max_llm_calls=10,enable_web=True,enable_wikidata=True,enable_gap_critic=gap,enable_verifier=ver,kg_max_triples=40,keep_debug=True))
  s.contexts=contexts(d,s);s.params.enable_web=web;s.params.enable_wikidata=web;s.tokens=tokens;s.alias=alias;s.labels=s._infer_relation_types_from_doc(d);s.rowid=rid(d);s.trace=[];s.diag=Counter();s.usage=Counter()
  dd=copy.deepcopy(d);pred=s.predict_relations(dd,relation_types=s.labels,few_shots=shots)
  result=dict(row_hash=rid(d),document_id=did(d),variant=name,pred_relations=pred,diagnostics=dict(s.diag),usage=dict(s.usage),trace=s.trace,debug=dd.get('_debug',{}));write(f,result);return result
 reports={}
 for name in variants:
  pending=[d for d in pop if not (base/'variants'/name/'records'/(rid(d)+'.json')).exists()]
  print(f'[{name}] cached={len(pop)-len(pending)} pending={len(pending)}',flush=True)
  for i in range(0,len(pending),a.batch):
   batch=pending[i:i+a.batch];errs=[]
   with ThreadPoolExecutor(max_workers=a.workers) as pool:
    futs={pool.submit(work,d,name):did(d) for d in batch}
    for fut in as_completed(futs):
     try:fut.result()
     except Exception as e:errs.append((futs[fut],repr(e)))
   print(f'[{name}] saved={len(batch)-len(errs)}/{len(batch)} errors={len(errs)}',flush=True)
   if errs:raise RuntimeError('Resume safe: '+repr(errs[:3]))
  records=[read(base/'variants'/name/'records'/(rid(d)+'.json')) for d in pop];m=metrics(pop,records,RelationEvalAggregator)
  target=base/'variants'/name/f'{a.stage}_{len(pop)}';target.mkdir(parents=True,exist_ok=True);predfile=target/'predictions.jsonl';tmp=predfile.with_suffix('.tmp')
  with tmp.open('w',encoding='utf8') as f:
   for d,r in zip(pop,records):f.write(json.dumps(dict(d,pred_relations=r['pred_relations']),ensure_ascii=False)+'\n')
  os.replace(tmp,predfile);off=evaluate_relations(gold_path=data,pred_path=predfile,doc_type_filter='dev',ignore_labels=['null']);c=off['counts']
  if (c['tp'],c['fp'],c['fn'],c['num_docs_eval'])!=(m['tp'],m['fp'],m['fn'],len(pop)):raise RuntimeError('Evaluator mismatch')
  # Per-node accounting is derived from saved call traces for both old and new records.
  _,gap,ver,_,_=VARIANTS[name];roles=['base']+(['gap'] if gap else [])+(['verifier'] if ver else [])
  by_role={role:dict(calls=0,truncated=0,empty=0) for role in roles}
  for rec in records:
   for role,trace in zip(roles,rec.get('trace',[])):
    x=by_role[role];x['calls']+=1;x['truncated']+=trace.get('finish_reason')=='length';x['empty']+=not bool(trace.get('raw_answer','').strip())
  m['agent_call_diagnostics']=by_role
  m['official_evaluator']=off;m['variant_settings']=VARIANTS[name];write(target/'metrics.json',m);reports[name]=m
  print(f'=== {a.stage} {name}: F1={m["f1"]:.4f}% P={m["precision"]:.4f}% R={m["recall"]:.4f}% TP={m["tp"]} FP={m["fp"]} FN={m["fn"]} calls={m["diagnostics"].get("llm_calls",0)} trunc={m["diagnostics"].get("truncated_calls",0)} ===',flush=True)
  print('  per-agent: '+canon(by_role)+'; usage: '+canon(m['usage']),flush=True)
  summary_name=f'{a.stage}_{len(pop)}_summary.json' if not a.shortlist else f'{a.stage}_{len(pop)}_shortlist_{sha(variants)[:12]}_summary.json'
  write(base/summary_name,reports)
 if a.stage=='tune':
  rank=sorted(reports,key=lambda name:(-reports[name]['f1'],reports[name]['diagnostics'].get('llm_calls',0),name));print('TUNING RANKING:',[(name,round(reports[name]['f1'],4)) for name in rank],flush=True)
  if len(pop)==len(tune):write(lockpath,{'winner':rank[0],'protocol_sha':sha(identity),'tuning_n':len(pop),'rank':rank,'candidate_variants':variants});print('WINNER LOCKED: '+rank[0],flush=True)
 else:print('FINAL: '+a.stage+'; '+variants[0],flush=True)
if __name__=='__main__':main()
