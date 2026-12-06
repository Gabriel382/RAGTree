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
PREVIOUS_VARIANTS = dict(VARIANTS)
PREVIOUS_SHA = '0b2711ad59b9990686d00373d2a812072cb1662d6ea9b82a24858e3fba9339d4'
# All new variants: alias normalization, gap + verifier + web/wiki on.
# name -> (base, gap, verifier token caps), effort, gap rounds, KG mode
EXTRA = {
 'asym_16_8_8': ((16384,8192,8192),None,1,'historical'),
 'asym_8_16_8': ((8192,16384,8192),None,1,'historical'),
 'asym_8_8_16': ((8192,8192,16384),None,1,'historical'),
 'asym_16_16_8': ((16384,16384,8192),None,1,'historical'),
 'asym_8_4_4': ((8192,4096,4096),None,1,'historical'),
 'asym_16_8_4': ((16384,8192,4096),None,1,'historical'),
 'effort_low_8k': ((8192,8192,8192),'low',1,'historical'),
 'effort_medium_8k': ((8192,8192,8192),'medium',1,'historical'),
 'effort_high_8k': ((8192,8192,8192),'high',1,'historical'),
 'iterative_2gap_8k': ((8192,8192,8192),None,2,'historical'),
 'iterative_3gap_8k': ((8192,8192,8192),None,3,'historical'),
 'trainkg_8k': ((8192,8192,8192),None,1,'train_lexical'),
 'trainkg_2gap_8k': ((8192,8192,8192),None,2,'train_lexical'),
}
VARIANTS.update({k:(v[0][0],True,True,True,True) for k,v in EXTRA.items()})
def settings(name):
 cap,gap,ver,alias,web=VARIANTS[name]
 caps,effort,rounds,kg=EXTRA.get(name,((cap,cap,cap),None,int(gap),'historical'))
 return dict(caps=dict(zip(('base','gap','verifier'),caps)),effort=effort,rounds=rounds,kg=kg,gap=gap,verifier=ver,alias=alias,web=web)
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

def mention_keys(ent):
 if not isinstance(ent,dict):return set()
 typ=str(ent.get('type') or '').casefold().strip()
 out=set()
 for m in ent.get('mentions') or []:
  if not isinstance(m,dict):continue
  for field in ('trigger_word','text'):
   if not isinstance(m.get(field),str):continue
   t=' '.join(m[field].casefold().split())
   if len(t)>=3 and any(c.isalpha() for c in t):out.add((typ,t))
 return out

class TrainingKG:
 """Deterministic mention+type lexical one-hop retrieval, not entity linking truth.
 Verify complete training-only graph with archived original builder before indexing.
 Never read evaluation gold relations for retrieval. No eval entity-ID joins across documents.
 """
 def __init__(self, payload, data, docs):
  from ragtree.kg.local_graphstore import LocalGraphStore
  spec=importlib.util.spec_from_file_location('final_original_kg_builder',ARCH/'scripts/build_kg_from_preprocessed.py')
  mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
  g=LocalGraphStore();n=0;source=set()
  for d in mod._iter_docs(data,doc_types=['train_annotated'],skip=0,limit=None):
   n+=1;source.add(did(d))
   for eid,ent in (d.get('entities') or {}).items():
    if isinstance(eid,str):g.upsert_node(eid,{'type':ent.get('type'),'mentions':ent.get('mentions',[])})
   for h,r,t,meta in mod._extract_triples_from_doc(d):g.add_edge(h,r,t,meta)
  if not n or source & {did(d) for d in docs if d.get('type')=='dev'}:raise RuntimeError('Train KG document overlap or empty train')
  graph=g.to_dict();expected=dict(num_docs=n,num_triples=len(g._edges),num_nodes=len(g._nodes),num_edges=len(g._edges))
  if payload.get('graph')!=graph or payload.get('stats')!=expected:raise RuntimeError('Train KG differs from exact original archived builder')
  self.nodes=graph['nodes'];self.edges=graph['edges'];self.bykey={};self.incident={};self.keys={}
  for i,e in enumerate(self.edges):
   if e['meta'].get('document_id') not in source or e['meta'].get('source')!='gold':raise RuntimeError('Nontraining KG edge')
   for eid in (e['head'],e['tail']):self.incident.setdefault(eid,set()).add(i)
  for eid in self.incident:
   keys=mention_keys(self.nodes.get(eid,{}));self.keys[eid]=keys
   for k in keys:self.bykey.setdefault(k,set()).add(eid)
  print('TRAIN KG VERIFIED:',expected,'source/evaluation overlap=0',flush=True)
 def retrieve(self,doc,limit=40):
  # Only unique mention/type keys inside the query document can anchor edges.
  query={}
  for eid,ent in (doc.get('entities') or {}).items():
   for k in mention_keys(ent):query.setdefault(k,set()).add(eid)
  linked={};candidates=set()
  for k,ids in query.items():
   if len(ids)!=1:continue
   for train_id in self.bykey.get(k,()):linked.setdefault(train_id,set()).update(ids)
  anchors={k:next(iter(v)) for k,v in linked.items() if len(v)==1}
  for eid in anchors:candidates.update(self.incident[eid])
  # Prioritize evidence matching both endpoints, then a single anchor. Use names
  # for the unmatched endpoint rather than exporting its unrelated train entity ID.
  def label(eid):
   names=sorted(k[1] for k in self.keys.get(eid,()))
   if not names:return None
   if eid in anchors:
    matched=sorted(k[1] for k in self.keys[eid] if query.get(k)=={anchors[eid]})
    return 'query '+anchors[eid]+' (lexical: '+matched[0]+')'
   return 'training entity: '+names[0]
  ranked=[]
  for i in candidates:
   e=self.edges[i];h,t=e['head'],e['tail'];a,b=label(h),label(t)
   if a is None or b is None:continue
   if h in anchors and t in anchors and anchors[h]==anchors[t]:continue
   ranked.append((-(int(h in anchors)+int(t in anchors)),a,str(e['rel']),b))
  unique=sorted(set(ranked))[:limit]
  return [[a,r,b] for _,a,r,b in unique]

def request_for(messages,settings,role):
 body=dict(model=MODEL,messages=messages,temperature=0.0,max_tokens=settings['caps'][role],provider={'order':['coreweave','deepinfra'],'allow_fallbacks':True})
 if settings['effort'] is not None:
  body['reasoning']={'effort':settings['effort']};body['provider']['require_parameters']=True
 return body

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
 p.add_argument('--shortlist',help='Optional comma-separated configuration names.');p.add_argument('--top',type=int,help='On --stage tune --sample all: select top N from the complete 20-document pilot automatically.');a=p.parse_args()
 if a.top is not None and (a.stage!='tune' or a.sample!='all' or a.shortlist or not 1<=a.top<=len(VARIANTS)):p.error('--top requires tune --sample all and no --shortlist')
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
   role=self.roles[len(self.trace)]
   body=request_for(messages,self.setting,role)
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
   self.trace.append({'request_hash':h,'role':role,'finish_reason':choice.get('finish_reason'),'raw_answer':str(answer),'response_path':str(f),'provider':data.get('provider'),'model':data.get('model'),'usage':data.get('usage')})
   return str(answer)
  def predict_relations(self,doc,relation_types=None,few_shots=None):
   if self.setting['rounds']<=1:
    return super().predict_relations(doc,relation_types=relation_types,few_shots=few_shots)
   # Architectural variant: exact archived prompts, JSON parser, merge and
   # finalization semantics, with a bounded loop on the cumulative candidates.
   rel=list(relation_types) if relation_types else self._infer_relation_types_from_doc(doc)
   ctx=dict(ontology_ctx=self._ontology_context(doc),kg_ctx=self._kg_context(doc),web_ctx=self._web_context(doc),wikidata_ctx=self._wikidata_context(doc))
   def invoke(msg):
    obj=self._extract_json_object(self._call_llm(msg));return obj if isinstance(obj,dict) else None
   initial=invoke(self._build_base_extractor_messages(doc,rel,few_shots=few_shots or [],**ctx))
   base_pred=initial if initial is not None else {r:[] for r in rel}
   current=base_pred;round_outputs=[]
   for i in range(self.setting['rounds']):
    proposal=invoke(self._build_gap_critic_messages(doc,rel,current_pred=current,**ctx))
    merged=self._merge_prediction_dicts(rel,current,proposal or {});round_outputs.append(proposal or {})
    # Always perform round 1. Stop after it or later if there is no new candidate.
    unchanged=merged==self._merge_prediction_dicts(rel,current);current=merged
    if unchanged:break
   self.roles[len(self.trace)]= 'verifier'
   verified=invoke(self._build_verifier_messages(doc,rel,merged_pred=current,**ctx))
   raw=verified or current or {};raw=copy.deepcopy(raw)
   for r in rel:raw.setdefault(r,[])
   pred=self._normalize_relation_dict(self._normalize_pred_endpoints_to_entity_ids(doc,raw,rel),rel)
   doc.setdefault('_debug',{})['marag_iterative']=dict(base_pred_raw=base_pred,gap_rounds=round_outputs,merged_pred_raw=current,verified_raw=verified,llm_calls_used=len(self.trace))
   return pred
  def _ontology_context(self,doc):return self.contexts['ontology']
  def _kg_context(self,doc):return self.contexts['kg']
  def _web_context(self,doc):return self.contexts['web'] if self.params.enable_web else '(web disabled)'
  def _wikidata_context(self,doc):return self.contexts['wikidata'] if self.params.enable_wikidata else '(wikidata disabled)'
 def make(params):return Adapter(copy.copy(llmc),params=params,subontology_retriever=retriever,linking_method='llm_embedding',ontology_links_by_docid=linksmap,kg_triples_by_docid=kgmap)
 probe=make(MARAGParams(enable_web=True,enable_wikidata=True,max_llm_calls=10));kg_hits=sum(bool(probe._resolve_doc_kg_triples(d)) for d in dev);onto_hits=sum(probe._resolve_doc_ontology_links(d) is not None for d in dev)
 identity={'archive':archive_hash,'script':sha(Path(__file__).read_bytes()),'artifacts':{str(x.relative_to(repo)):sha(x.read_bytes()) for x in (data,links,kg,ttl)},'model':MODEL,'variants':{k:list(v) for k,v in VARIANTS.items()},'shot_ids':sorted(demo_ids),'tune_ids':[did(d) for d in tune],'holdout_ids':[did(d) for d in hold],'kg_context_docs':kg_hits,'ontology_link_docs':onto_hits,'kg_map_keys_count':len(kgmap),'schema':'historical per-doc gold relation keys','route':'preferred coreweave/deepinfra fallback','temperature':0.0}
 identity['extra_settings']={k:settings(k) for k in EXTRA}
 identity['kg_variant']='exact archived train graph; unique query mention+type anchors; deterministic lexical incident evidence; 40 triples; no dev edges'
 identity_path=base/'protocol.json'
 migration=None
 if identity_path.exists():
  previous=read(identity_path)
  if previous!=identity:
   expected_old={k:v for k,v in identity.items() if k not in ('extra_settings','kg_variant')}
   expected_old['variants']={k:list(v) for k,v in PREVIOUS_VARIANTS.items()};expected_old['script']=PREVIOUS_SHA
   if previous!=expected_old:raise RuntimeError('Protocol mismatch: previous 13-variant script/input identity differs; no migration performed')
   if (base/'selected.json').exists():raise RuntimeError('Prior winner locked; refusing to expand the search after lock')
   backup=base/'protocol_before_final_extension.json'
   if backup.exists() and read(backup)!=previous:raise RuntimeError('Previous final-extension protocol backup mismatch')
   migration=previous
   print('FINAL EXTENSION MIGRATION VERIFIED: previous 13 configurations, source/input hashes and split unchanged; 13 new configurations.',flush=True)
 else:
  print('No existing protocol: starting a fresh campaign.',flush=True)
 print(f'DocRED: {len(dev)} dev; historical three shots={sorted(demo_ids)}; tune={len(tune)}, untouched holdout={len(hold)}',flush=True)
 print(f'Historical KG loader returned {len(kgmap)} keys; usable per-document KG context={kg_hits}/998; ontology links={onto_hits}/998',flush=True)
 print('Original max_llm_calls=10, but topology has at most 3 calls; original max_tokens=1024. Gold-derived schema retained.',flush=True)
 print('Variants: '+canon({k:settings(k) for k in VARIANTS}),flush=True)
 lockpath=base/'selected.json'
 if a.stage=='tune':
  if lockpath.exists():raise RuntimeError('Winner already locked; do not tune again on this experiment')
  n=len(tune) if a.sample=='all' else int(a.sample)
  if not 1<=n<=len(tune):p.error('tune sample must be 1..80 or all')
  pop=tune[:n];variants=list(VARIANTS) if not a.shortlist else list(dict.fromkeys(x.strip() for x in a.shortlist.split(',') if x.strip()))
  if a.top is not None:
   pilot_path=base/'tune_20_summary.json'
   if not pilot_path.exists():raise RuntimeError('Complete final 20-document pilot before --top')
   pilot=read(pilot_path)
   if set(pilot)!=set(VARIANTS) or any(m.get('n_docs')!=20 for m in pilot.values()):raise RuntimeError('Incomplete final pilot; run all 26 variants on 20 documents')
   variants=sorted(pilot,key=lambda name:(-pilot[name]['f1'],pilot[name]['diagnostics'].get('llm_calls',0),name))[:a.top]
   # Keep the previous 8k winner as a reference in the final selection.
   if 'tokens8192_alias' not in variants:variants.append('tokens8192_alias')
   print('FROZEN SHORTLIST:',variants,flush=True)
  if not variants or any(x not in VARIANTS for x in variants):p.error('Unknown or empty shortlist; use the printed variant names')
 else:
  if not lockpath.exists():raise RuntimeError('Run complete tuning with --stage tune --sample all first')
  lock=read(lockpath)
  if lock['protocol_sha']!=sha(identity):raise RuntimeError('Winner protocol mismatch')
  variants=[lock['winner']];pop=hold if a.stage=='holdout' else dev
 print(f'Stage={a.stage} docs={len(pop)} variants={len(variants)} execute={a.execute}',flush=True)
 # Verify the train graph before any new paid calls (including free preflight).
 trainkg=TrainingKG(read(kg),data,docs) if any(settings(v)['kg']=='train_lexical' for v in variants) else None
 if trainkg is not None and a.stage=='tune':
  coverage=[len(trainkg.retrieve(d)) for d in pop];print(f'TRAIN KG lexical coverage: {sum(x>0 for x in coverage)}/{len(pop)} tuning docs; triples total={sum(coverage)}; max=40',flush=True)
 if not a.execute:return
 api_key=os.environ.get('OPENROUTER_API_KEY')
 if not api_key:raise RuntimeError('OPENROUTER_API_KEY missing')
 if migration is not None:
  write(base/'protocol_before_final_extension.json',migration)
 write(identity_path,identity)
 if a.stage=='tune' and len(pop)==len(tune):
  shortlist_path=base/'final_shortlist.json';selected_candidates={'protocol_sha':sha(identity),'variants':variants}
  if shortlist_path.exists() and read(shortlist_path)!=selected_candidates:raise RuntimeError('80-document shortlist already frozen; rerun identical command')
  write(shortlist_path,selected_candidates)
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
  s.contexts=copy.deepcopy(contexts(d,s));s.params.enable_web=web;s.params.enable_wikidata=web;s.tokens=tokens;s.alias=alias;s.labels=s._infer_relation_types_from_doc(d);s.rowid=rid(d);s.trace=[];s.diag=Counter();s.usage=Counter()
  s.setting=settings(name);s.roles=['base']+['gap']*s.setting['rounds']+(['verifier'] if ver else [])
  if s.setting['kg']=='train_lexical':
   triples=trainkg.retrieve(d);s.diag['kg_retrieved_triples']=len(triples);s.diag['kg_retrieval_hits']=int(bool(triples))
   if triples:
    s.contexts['kg']='### Training KG lexical evidence (surface/type matches, not verified identities)\n'+'\n'.join(f'- {h} | {r} | {t}' for h,r,t in triples)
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
  by_role={role:dict(calls=0,truncated=0,empty=0) for role in roles};providers=Counter()
  for rec in records:
   for i,trace in enumerate(rec.get('trace',[])):
    role=trace.get('role') or roles[i];x=by_role[role];x['calls']+=1;x['truncated']+=trace.get('finish_reason')=='length';x['empty']+=not bool(trace.get('raw_answer','').strip())
    providers[trace.get('provider') or 'not logged in old trace']+=1
  m['provider_counts']=dict(providers);m['final_settings']=settings(name)
  m['agent_call_diagnostics']=by_role
  m['official_evaluator']=off;m['variant_settings']=VARIANTS[name];write(target/'metrics.json',m);reports[name]=m
  print(f'=== {a.stage} {name}: F1={m["f1"]:.4f}% P={m["precision"]:.4f}% R={m["recall"]:.4f}% TP={m["tp"]} FP={m["fp"]} FN={m["fn"]} calls={m["diagnostics"].get("llm_calls",0)} trunc={m["diagnostics"].get("truncated_calls",0)} ===',flush=True)
  print('  per-agent: '+canon(by_role)+'; usage: '+canon(m['usage'])+'; providers: '+canon(m['provider_counts']),flush=True)
  if settings(name)['kg']=='train_lexical':print('  KG docs with retrieved evidence: '+str(m['diagnostics'].get('kg_retrieval_hits',0))+'/'+str(len(pop))+'; triples: '+str(m['diagnostics'].get('kg_retrieved_triples',0)),flush=True)
  summary_name=f'{a.stage}_{len(pop)}_summary.json' if not a.shortlist and a.top is None else f'{a.stage}_{len(pop)}_shortlist_{sha(variants)[:12]}_summary.json'
  write(base/summary_name,reports)
 if a.stage=='tune':
  rank=sorted(reports,key=lambda name:(-reports[name]['f1'],reports[name]['diagnostics'].get('llm_calls',0),name));print('TUNING RANKING:',[(name,round(reports[name]['f1'],4)) for name in rank],flush=True)
  if len(pop)==len(tune):write(lockpath,{'winner':rank[0],'protocol_sha':sha(identity),'tuning_n':len(pop),'rank':rank,'candidate_variants':variants});print('WINNER LOCKED: '+rank[0],flush=True)
 else:print('FINAL: '+a.stage+'; '+variants[0],flush=True)
if __name__=='__main__':main()
