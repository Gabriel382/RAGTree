#!/usr/bin/env python3
"""KBS offline audit v2. Read-only benchmark inputs; no model clients or networking."""
import argparse, csv, hashlib, itertools, json, math, os, re, statistics, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

DS={'eventstoryline':443,'fincausal':967,'docred_causal':998,'causalbank':1080,'maven_ere':3516}
METHODS=['baseline','icl','cot','growlrag','ograg','chunk_orag','byokg','community','triple','simple','arag','marag']
MODELS=['gptoss','gemma']
ALIASES={'baseline':['baseline','baseline_normalized'],'icl':['icl','icl_3shot_normalized'],'cot':['cot','cot_2call_normalized'],'growlrag':['growlrag'],'ograg':['ograg'],'chunk_orag':['chunk_orag'],'byokg':['byokg','kg_rag'],'community':['community','community_kgrag'],'triple':['triple','triple_kg_rag'],'simple':['simple','langgraph_agentic_simple','simpleagenticrag'],'arag':['arag','agentic_hybrid','langgraph_agentic_hybrid'],'marag':['marag']}
GEM={'baseline':'baseline_normalized','icl':'icl_3shot_normalized','cot':'cot_2call_normalized','growlrag':'growlrag_3shot','ograg':'ograg_3shot','chunk_orag':'chunk_orag_3shot','byokg':'byokg_3shot_budget_v2','community':'community_3shot_native','triple':'triple_3shot_edge_repaired_v3','marag':'marag_hybrid_v1'}
REF={'ograg':6,'chunk_orag':12,'community_kgrag':3,'icl':0,'arag':0}

def load(p): return json.loads(p.read_text(encoding='utf-8'))
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def outjson(p,x): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def csvout(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True); rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='',encoding='utf-8') as f:
  if fields:
   w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def triples(x):
 if not isinstance(x,dict):raise ValueError('relation dictionary missing')
 return {(k,a[0],a[1]) for k,v in x.items() if k!='null' and isinstance(v,list) for a in v if isinstance(a,list) and len(a)==2 and all(isinstance(z,str) for z in a)}
def counts(g,p):return np.array([len(g&p),len(p-g),len(g-p)],dtype=np.int64)
def f1(a):
 a=np.asarray(a); den=2*a[...,0]+a[...,1]+a[...,2];return np.divide(2*a[...,0],den,out=np.zeros_like(den,dtype=float),where=den!=0)
def metrics(a):
 t,p,n=map(int,a);return dict(tp=t,fp=p,fn=n,precision=t/(t+p) if t+p else 0.,recall=t/(t+n) if t+n else 0.,f1=float(f1(a)))
def bootstrap(a,b=None,reps=2000,seed=913):
 rng=np.random.default_rng(seed);n=len(a);vals=[]
 for start in range(0,reps,128):
  idx=rng.integers(0,n,size=(min(128,reps-start),n));v=f1(a[idx].sum(1));vals.extend(v if b is None else v-f1(b[idx].sum(1)))
 return [float(x) for x in np.quantile(vals,[.025,.975])]
def permutation(a,b,reps=10000,seed=914):
 rng=np.random.default_rng(seed);obs=float(f1(a.sum(0))-f1(b.sum(0)));d=a-b;sa=a.sum(0);sb=b.sum(0);extreme=0
 for start in range(0,reps,128):
  sw=rng.integers(0,2,size=(min(128,reps-start),len(a)),dtype=np.int8);shift=sw.astype(np.int64)@d;null=f1(sa-shift)-f1(sb+shift);extreme+=int(np.sum(np.abs(null)>=abs(obs)-1e-12))
 return (extreme+1)/(reps+1)
def holm(rows):
 valid=sorted([r for r in rows if isinstance(r.get('p'),(float,int))],key=lambda r:r['p']);prev=0.
 for i,r in enumerate(valid):prev=max(prev,min(1.,(len(valid)-i)*r['p']));r['p_holm']=prev;r['significant_0_05']=prev<.05
 return rows

def firstdict(r,keys):
 for k in keys:
  if isinstance(r.get(k),dict):return r[k]
 return None
def docid(r):return str(r.get('document_id') or r.get('doc_id') or r.get('id') or '')
def prediction(r):return firstdict(r,['pred_relations','predicted_relations','prediction','pred','relations_pred','predictions','predicted'])
def gold(r):return firstdict(r,['gold_relations','gold','relations_gold','gold_relation_dict','relations'])
def raw_rows(p):
 with p.open(encoding='utf8') as f:
  for l in f:
   if l.strip():yield json.loads(l)
def unwrap(s):
 m=re.fullmatch(r'\s*```(?:json)?\s*\n?(.*?)\s*```\s*',s,flags=re.I|re.S)
 return m.group(1).strip() if m else s
# Exact alias/structure behavior from archived baseline_relations.py.
def baseline_parse(s,labels):
 try:o=json.loads(s)
 except (ValueError,TypeError):return None
 if not isinstance(o,dict):return None
 aliases={}
 for r in labels:
  aliases[r]=r
  if ':' in r:
   code,label=(x.strip() for x in r.split(':',1))
   if code:aliases[code]=r
   if label:aliases[label]=r;aliases[label.lower()]=r
 out={r:[] for r in labels}
 for k,v in o.items():
  k=k.strip();c=aliases.get(k) or aliases.get(k.lower())
  if c is not None and isinstance(v,list):out[c].extend(a for a in v if isinstance(a,list) and len(a)==2 and all(isinstance(z,str) for z in a))
 return out

def cluster(records):
 # Duplicate rows sharing document IDs are resampled as a single cluster.
 acc=defaultdict(lambda:np.zeros(3,dtype=np.int64)); signatures=defaultdict(list)
 for r in records:acc[r['id']]+=r['counts'];signatures[r['id']].append(r['gold_sig'])
 return {k:(acc[k],tuple(sorted(signatures[k]))) for k in acc}
def compare(a,b,reps,perms,base):
 common=sorted(set(a)&set(b));matched=[k for k in common if a[k][1]==b[k][1]]
 # Do not silently remove discordant gold documents.
 if len(matched)!=len(common) or not matched:return dict(base,status='gold mismatch or no shared IDs',shared_ids=len(common),matched_ids=len(matched))
 aa=np.stack([a[k][0] for k in matched]);bb=np.stack([b[k][0] for k in matched]);lo,hi=bootstrap(aa,bb,reps)
 return dict(base,status='ok',shared_ids=len(matched),a_ids=len(a),b_ids=len(b),same_population=len(matched)==len(a)==len(b),a_f1=float(f1(aa.sum(0))),b_f1=float(f1(bb.sum(0))),delta=float(f1(aa.sum(0))-f1(bb.sum(0))),delta_ci_low=lo,delta_ci_high=hi,p=permutation(aa,bb,perms))

def summarize(records,reps,meta):
 cl=cluster(records);a=np.stack([v[0] for v in cl.values()]);lo,hi=bootstrap(a,reps=reps);total=a.sum(0)
 per=defaultdict(lambda:np.zeros(3,dtype=np.int64));strata=defaultdict(lambda:np.zeros(3,dtype=np.int64));nstr=Counter()
 for r in records:
  g,p=r['g'],r['p'];labels={x[0] for x in g|p}
  for l in labels:per[l]+=counts({x for x in g if x[0]==l},{x for x in p if x[0]==l})
  k='0' if not g else '1' if len(g)==1 else '2-4' if len(g)<5 else '5+';strata[k]+=r['counts'];nstr[k]+=1
 s=dict(meta,n=len(records),unique_docs=len(cl),**metrics(total),ci_low=lo,ci_high=hi,macro_relation_f1=statistics.mean(float(f1(x)) for x in per.values()) if per else 0.,gold_no_prediction=sum(bool(r['g']) and not r['p'] for r in records),empty_prediction=sum(not r['p'] for r in records))
 return s,[dict(meta,label=k,**metrics(v)) for k,v in sorted(per.items())],[dict(meta,gold_density=k,n=nstr[k],**metrics(v)) for k,v in sorted(strata.items())],cl

def row(id,g,p):return dict(id=id,g=g,p=p,gold_sig=digest(sorted(g)),counts=counts(g,p))
def usage_fields(rows):
 # Saved per-document aggregate usage, never infer missing as zero.
 out={}
 for k in ('prompt_tokens','completion_tokens','total_tokens','cost','reasoning_tokens'):
  vals=[r.get('usage',{}).get(k) for r in rows if isinstance(r.get('usage'),dict)];vals=[v for v in vals if isinstance(v,(int,float)) and math.isfinite(v)];out[k+'_observed']=sum(vals) if vals else None;out[k+'_covered_rows']=len(vals)
 for k in ('elapsed_seconds','retrieval_and_prompt_seconds'):
  vals=[r[k] for r in rows if isinstance(r.get(k),(float,int)) and math.isfinite(r[k])];out[k+'_sum']=sum(vals) if vals else None;out[k+'_covered_rows']=len(vals)
 for k in ('parse_ok','empty_content','trimmed_retrieval','native_json_valid','strict_json_valid','has_context','nonempty_context'):
  vals=[r[k] for r in rows if isinstance(r.get(k),bool)];out[k+'_true']=sum(vals) if vals else None;out[k+'_covered_rows']=len(vals)
 vals=[r['finish_reason'] for r in rows if isinstance(r.get('finish_reason'),str)];out['length_count']=vals.count('length') if vals else None;out['finish_covered_rows']=len(vals)
 return out

def supplementary(repo,out,reps,perms):
 reports=[];per=[];strata=[];audits=[];errors=[];groups={};resources=[];expected=set();execution=[]
 for model in MODELS:
  root=repo/'results'/('kbs_gptoss_supp_local_v1' if model=='gptoss' else 'kbs_gemma_supp_local_v1')
  for stage,n,dslist in [('k',100,['eventstoryline','docred_causal','maven_ere']),('budget',100,['eventstoryline','docred_causal','maven_ere']),('seeds',50,['eventstoryline','docred_causal']),('prompts',50,['eventstoryline','docred_causal'])]:
   for ds in dslist:
    dr=root/f'n{n}_out4096'/ds;dirs=sorted((dr/'conditions'/stage).glob('*/condition.json'));target={'k':11,'budget':10,'seeds':15,'prompts':15}[stage]
    if len(dirs)!=target:errors.append(dict(model=model,dataset=ds,stage=stage,error=f'{len(dirs)}/{target} conditions'))
    for cp in dirs:
     try:
      c=load(cp);meta=dict(model=model,dataset=ds,**c);tag=cp.parent.name;rr=[load(p) for p in sorted((cp.parent/'rows').glob('*.json'))];pop=load(dr/'population.json');ids={x['index']:(x['document_id'],x['row_sha']) for x in pop['sample']}
      if len(rr)!=n or len(ids)!=n or {r['index'] for r in rr}!=set(ids):raise ValueError('population size/index mismatch')
      if model=='gemma':
       other=repo/'results/kbs_gptoss_supp_local_v1'/f'n{n}_out4096'/ds/'population.json'
       if not other.exists() or load(other)!=pop:raise ValueError('GPT-OSS population/artifact manifest mismatch')
      native=[];normalized=[];audit=Counter()
      for r in rr:
       i=r['index'];did,hs=ids[i]
       if did!=r['document_id'] or hs!=r['row_sha']:raise ValueError('row identity mismatch')
       g=triples(r['gold']);p=triples(r['pred_relations']);native.append(row(did,g,p));q=p
       if list(counts(g,p))!=r['counts']:raise ValueError('saved counts mismatch')
       if c['method']=='icl':
        key=r['request_sha'];resp=load(dr/'responses'/f'{key}.json')
        if resp['request_sha']!=key or digest(resp['response'])!=resp['response_sha']:raise ValueError('response checksum mismatch')
        prep=load(dr/'prepared'/f'{i:06d}-{hs[:16]}'/'icl_k0.json');labels=prep['identity']['labels']
        if prep['identity']['row_sha']!=hs:raise ValueError('prepared row mismatch')
        ch=resp['response']['choices'][0];answer=ch['message'].get('content') or '';bare=baseline_parse(answer,labels);clean=unwrap(answer);fixed=baseline_parse(clean,labels)
        audit['rows']+=1;audit['bare_json_valid']+=bare is not None;audit['outer_fence']+=clean!=answer;audit['normalized_json_valid']+=fixed is not None;audit['length']+=ch.get('finish_reason')=='length'
        if bare is not None and triples(bare)!=p:raise ValueError('native parser differs from reproduced baseline parser')
        if clean!=answer and bare is None and fixed is not None:q=triples(fixed);audit['fence_recovered']+=1
        audit['prediction_changed']+=q!=p
       normalized.append(row(did,g,q))
      for policy,rs in [('historical',native),('outer_fence_icl',normalized)]:
       m=dict(meta,policy=policy);s,pr,st,cl=summarize(rs,reps,m);reports.append(s);per+=pr;strata+=st;groups[model,ds,stage,tag,policy]=(s,cl)
      resources.append(dict(meta,**usage_fields(rr)))
      if c['method']=='icl':audits.append(dict(meta,**audit,original_f1=float(f1(sum((x['counts'] for x in native),np.zeros(3,dtype=int)))),normalized_f1=float(f1(sum((x['counts'] for x in normalized),np.zeros(3,dtype=int))))))
     except Exception as e:errors.append(dict(model=model,dataset=ds,stage=stage,path=str(cp),error=str(e)))
 for model in MODELS:
  root=repo/'results'/('kbs_gptoss_supp_local_v1' if model=='gptoss' else 'kbs_gemma_supp_local_v1')
  for n in (100,50):
   for ds in ('eventstoryline','docred_causal','maven_ere') if n==100 else ('eventstoryline','docred_causal'):
    path=root/f'n{n}_out4096'/ds/'responses';rr=[];invalid=0
    for rp in sorted(path.glob('*.json')):
     try:
      r=load(rp);resp=r['response'];assert r['request_sha']==rp.stem and digest(resp)==r['response_sha'];rr.append(dict(usage=resp.get('usage',{}),elapsed_seconds=r.get('elapsed_seconds'),finish_reason=resp['choices'][0].get('finish_reason')))
     except Exception:invalid+=1
    execution.append(dict(model=model,dataset=ds,sample=n,unique_saved_requests=len(rr),invalid_checkpoints=invalid,**usage_fields(rr)))
 comparisons=[];variability=[]
 for key,(s,cl) in groups.items():
  model,ds,stage,tag,policy=key
  if policy!='outer_fence_icl':continue
  matches=[(x,y) for k,(x,y) in groups.items() if k[:3]==key[:3] and k[4]==policy and x['method']==s['method']]
  ref=[(x,y) for x,y in matches if (stage=='k' and x['k']==REF[s['method']] or stage=='budget' and x['extra_budget']==1024 or stage=='seeds' and x['seed']==42 or stage=='prompts' and x['prompt']=='original')]
  if len(ref)==1 and ref[0][0] is not s:comparisons.append(compare(cl,ref[0][1],reps,perms,dict(model=model,dataset=ds,stage=stage,condition=tag,reference='same-method reference')))
  if stage=='budget' and s['method']!='icl':
   refs=[(x,y) for k,(x,y) in groups.items() if k[:3]==key[:3] and k[4]==policy and x['method']=='icl' and x['extra_budget']==s['extra_budget']]
   if len(refs)==1:comparisons.append(compare(cl,refs[0][1],reps,perms,dict(model=model,dataset=ds,stage=stage,condition=tag,reference='ICL same cap')))
  if model=='gemma' and ('gptoss',ds,stage,tag,policy) in groups:comparisons.append(compare(cl,groups['gptoss',ds,stage,tag,policy][1],reps,perms,dict(model='gemma-gptoss',dataset=ds,stage=stage,condition=tag,reference='same condition GPT-OSS')))
  if stage in ('seeds','prompts') and len(matches)==3 and ((stage=='seeds' and s['seed']==42) or (stage=='prompts' and s['prompt']=='original')):
   vs=[x['f1'] for x,y in matches];variability.append(dict(model=model,dataset=ds,stage=stage,method=s['method'],mean_f1=statistics.mean(vs),sd_f1=statistics.stdev(vs),min_f1=min(vs),max_f1=max(vs)))
 for name,data in [('supplement_metrics',reports),('supplement_per_relation',per),('supplement_density',strata),('icl_fence_audit',audits),('supplement_comparisons',holm(comparisons)),('supplement_variability',variability),('supplement_resources',resources),('supplement_unique_execution',execution),('supplement_errors',errors)]:csvout(out/(name+'.csv'),data)
 print('SUPPLEMENT historical conditions:',sum(r['policy']=='historical' for r in reports),'/ 246; issues:',len(errors),flush=True)
 return reports,errors

# Main campaign run identification: prefer known historical final locations, not best scores.
def classify(path):
 parts=path.parts; s='/'.join(parts).lower()
 if len(parts)==3 and parts[:2]==('data','processed'):
  match=re.fullmatch(r'('+'|'.join(DS)+r')\.cot\.vllm\.jsonl',parts[-1])
  return ('gptoss',match.group(1),'cot') if match else None
 ds=[d for d in DS if d in parts]
 if not ds:
  if any(k in s for k in ('original_notebook_docred','original_notebook_growlrag_docred','agentic_docred_final','marag_docred')):ds=['docred_causal']
  elif 'original_notebook_eventstoryline' in s:ds=['eventstoryline']
  elif 'original_notebook_causalbank' in s:ds=['causalbank']
  elif 'original_notebook_maven_ere' in s:ds=['maven_ere']
 if len(ds)!=1:return None
 ds=ds[0];model='gemma' if 'kbs_gemma_local_v1' in s or 'gemma_agentic' in s else 'gptoss' if 'kbs_provider_ab' in s or 'main_gpt' in parts or 'kbs_closeout_local' in s else None
 if not model:return None
 if 'marag_docred_tuning_v1' in s:
  return ('gptoss','docred_causal','marag') if s.endswith('/variants/asym_16_8_4/holdout_915/predictions.jsonl') else None
 if any(x in s for x in ('/tune/','/probe/','/pilot/','/evaluations_without_demonstrations/','/holdout/','/diagnostic/','/sample_','/supp_','/main_qwen/')):return None
 method=None
 for m in ['marag','simple','arag','chunk_orag','growlrag','ograg','byokg','community','triple','cot','icl','baseline']:
  if any(x in parts for x in ALIASES[m]):method=m;break
 if not method:
  if model=='gemma':
   method=next((m for m,p in GEM.items() if any(x.startswith(p) for x in parts)),None)
  elif 'original_byokg_three_shots' in s:method='byokg'
  elif 'original_notebook' in s:method='growlrag'
  elif '/marag_' in s:method='marag'
 if not method:return None
 # Prevent accidental use of the known unrepaired Gemma triple runs.
 if model=='gemma' and method=='triple' and 'triple_3shot_edge_repaired_v3' not in s:return None
 if model=='gemma' and method=='byokg' and 'byokg_3shot_budget_v2' not in s:return None
 return model,ds,method


# Logged final F1 percentages: identity fingerprints, not model selection by quality.
# Values with two decimals use a 0.006 percentage-point tolerance.
GEM_LOG={
 'baseline':[5.20,95.72,14.19,.82,4.51], 'icl':[8.37,96.34,18.90,1.40,7.26],
 'cot':[7.48,85.54,16.37,1.02,8.83], 'growlrag':[12.74,96.42,22.02,2.85,8.95],
 'ograg':[8.0674,95.5457,17.6078,3.8967,5.0667], 'chunk_orag':[11.4676,95.2222,20.4494,1.5293,6.1827],
 'byokg':[5.0327,85.5407,13.2496,.1984,82.2148], 'community':[12.5763,95.0140,10.7225,6.1203,3.7428],
 'triple':[14.9432,95.5556,20.9768,2.2655,75.4847], 'marag':[8.2672,96.8869,39.4333,13.201,6.7142]}
GPT_LOG={'simple':[8.25,97.49,22.12,51.16,8.44],'arag':[7.31,98.97,15.55,54.13,7.91],
 'marag':[8.9290,98.8740,45.07794710106849,35.3102,7.2181], 'cot':[7.6214,84.0192,11.6520,1.5780,5.4138]}
def expected_f1(cell):
 model,ds,m=cell;v=(GEM_LOG if model=='gemma' else GPT_LOG).get(m)
 return v[list(DS).index(ds)] if v else None

def priority(path,cell):
 model,ds,m=cell;s=str(path).lower()
 if model=='gemma':
  if m in GEM and GEM[m] in s:return 10+(2 if 'repair' in s and m in ('growlrag','ograg') else 0)
  if m in ('simple','arag'):return 10
  return 0
 if m=='marag':
  expected={'eventstoryline':'marag_optimized_remaining_v1','fincausal':'4k_low_noverify/final','docred_causal':'asym_16_8_4','causalbank':'dense_complete_shots/final','maven_ere':'docred_transfer/final'}[ds]
  return 20 if expected in s else 0
 if m in ('simple','arag'):return 20 if ds=='docred_causal' and 'agentic_docred_final_v1' in s else 15 if 'original_agentic_3shot_v1' in s else 0
 if m in ('community','triple'):return 20 if 'original_remaining_kgrag_three_shots' in s else 0
 if m=='byokg':return 20 if 'original_byokg_three_shots' in s else 0
 if m in ('ograg','chunk_orag'):return 20 if 'original_ontology_methods_three_shots' in s else 0
 if m=='growlrag':return 20 if 'original_notebook' in s else 10 if 'openrouter/main_gpt' in s else 0
 if m=='cot':return 30 if '/data/processed/' in s else 0
 return 10 if 'main_gpt' in s and 'openrouter' in s else 0

def discovery(repo):
 # Read filenames only at this stage. No raw API response tree traversal beyond os.walk.
 root=repo/'results';sources={repo/'data/processed'/f'{ds}.cot.vllm.jsonl' for ds in DS if (repo/'data/processed'/f'{ds}.cot.vllm.jsonl').is_file()};groups=defaultdict(list)
 roots=[root/'kbs_gemma_local_v1',root/'kbs_provider_ab',root/'kbs_journal',root/'kbs_closeout_local_v1']
 roots += [p for p in root.glob('*gemma*agentic*') if p.is_dir()]
 for rt in roots:
  if not rt.exists():continue
  for d,dirs,files in os.walk(rt):
   dirs[:]=[x for x in dirs if x not in ('responses','prepared','legacy_shards','__pycache__','api_traces','traces','calls','cache','tune','probe','pilot','holdout','evaluations_without_demonstrations','main_qwen','reports')]
   p=Path(d)
   for name in files:
    if name.endswith('.jsonl') and ('prediction' in name.lower() or 'records' in name.lower()):sources.add(p/name)
    elif name in ('predictions.json','records.json'):sources.add(p/name)
    elif name=='record.json':
     # row path: run/rows/row-id/record.json or run/records/row-id/record.json
     base=next((q for q in p.parents if q.name in ('rows','records','checkpoints')),None)
     if base:groups[base].append(p/name)
    elif name.endswith('.json') and p.name in ('rows','records','checkpoints') and name not in ('manifest.json','metrics.json','summary.json','condition.json'):
     groups[p].append(p/name)
 return [(p,None) for p in sorted(sources)]+[(p,sorted(v)) for p,v in sorted(groups.items())]

def raw_population(repo,ds,method):
 p=repo/'data/preprocessed'/f'{ds}.jsonl';dd=defaultdict(list)
 for r in raw_rows(p):
  if ds=='docred_causal' and r.get('type')!='dev':continue
  if ds=='eventstoryline' and method=='byokg' and r.get('type')!='full':continue
  dd[docid(r)].append(r)
 return dd

def getrows(path,files):
 if files is not None:return [load(p) for p in files]
 if path.suffix=='.jsonl':return list(raw_rows(path))
 a=load(path)
 if isinstance(a,list):return a
 for k in ('records','predictions','rows','documents'):
  if isinstance(a,dict) and isinstance(a.get(k),list):return a[k]
 raise ValueError('unsupported file structure')

def sentence_set(entity):
 if not isinstance(entity,dict):return set()
 a=[]
 for m in [entity]+(entity.get('mentions') or []):
  if isinstance(m,dict):
   for k in ('sent_id','sentence_id','sentence_index'):
    v=m.get(k)
    if isinstance(v,int) and not isinstance(v,bool) and v>=0:a.append(v)
 return set(a)
def cross_sentence(g,p,raw):
 entities=raw.get('entities');out=Counter()
 if not isinstance(entities,dict):return out
 for label,h,t in g|p:
  a,b=sentence_set(entities.get(h)),sentence_set(entities.get(t))
  if not a or not b:continue
  stratum='cross_only' if not a&b else 'same_sentence_possible';x=(label,h,t)
  out[stratum+'_tp']+=int(x in g and x in p);out[stratum+'_fp']+=int(x in p and x not in g);out[stratum+'_fn']+=int(x in g and x not in p)
 return out

def validate_main(rr,pop,expected):
 if len(rr)!=expected:raise ValueError(f'rows {len(rr)}/{expected}')
 observed=Counter(); wanted=Counter((k,digest(sorted(triples(d['relations'])))) for k,docs in pop.items() for d in docs)
 if sum(wanted.values())!=expected:raise ValueError(f'raw population {sum(wanted.values())}/{expected}')
 records=[];cs=Counter();rowcross=0
 for r in rr:
  if not isinstance(r,dict):raise ValueError('non-object record')
  # Native benchmark predictions only; aliases are separate explicit policies.
  id=docid(r);pp=prediction(r);gg=gold(r)
  if not id or pp is None:raise ValueError('record missing id/predictions; keys='+','.join(r.keys())[:300])
  if id not in pop:raise ValueError('unknown evaluation document '+id)
  possible=pop[id]
  if gg is None:
   gs={digest(sorted(triples(d['relations']))) for d in possible}
   if len(gs)!=1:raise ValueError('ambiguous gold for duplicate ID '+id)
   gg=possible[0]['relations']
  g,p=triples(gg),triples(pp);sig=digest(sorted(g));observed[id,sig]+=1
  matching=[d for d in possible if digest(sorted(triples(d['relations'])))==sig]
  if not matching:raise ValueError('gold mismatch '+id)
  records.append(row(id,g,p))
  if len(matching)==1:
   cr=cross_sentence(g,p,matching[0]);cs.update(cr);rowcross+=bool(cr)
 if observed!=wanted:raise ValueError('evaluation population multiset mismatch')
 return records,cs,rowcross

# Evidence-based archival matching. Never infer identity from a synthetic ID suffix,
# row position, F1, or gold relations alone for an unknown document ID.
CONTENT_FIELDS=('text','sentence','sentences','title','entities','type')
STRONG_FIELDS=('text','sentence','sentences','entities')

def validate_recovered(rr,pop,expected):
 if len(rr)!=expected:raise ValueError(f'rows {len(rr)}/{expected}')
 raw=[(k,d) for k,docs in pop.items() for d in docs]
 if len(raw)!=expected:raise ValueError(f'raw population {len(raw)}/{expected}')
 byid=defaultdict(set);byhash=defaultdict(set);bycontent=defaultdict(set)
 for i,(k,d) in enumerate(raw):
  byid[k].add(i);byhash[digest(d)].add(i)
  for field in STRONG_FIELDS:
   if d.get(field):bycontent[field,digest(d[field])].add(i)
 used=set();records=[];cs=Counter();rowcross=0
 for r in rr:
  if not isinstance(r,dict) or r.get('status') in ('failed','pending','error','running'):raise ValueError('invalid/incomplete record')
  pp=prediction(r)
  if pp is None:raise ValueError('missing predictions')
  src=r.get('source_document') if isinstance(r.get('source_document'),dict) else r
  ident=docid(r) or docid(src);gg=gold(r)
  if gg is None:gg=gold(src)
  sig=digest(sorted(triples(gg))) if gg is not None else None
  candidates=set(byid.get(ident,()))
  hashes=[r[k] for k in ('doc_sha','row_sha') if isinstance(r.get(k),str) and re.fullmatch('[a-f0-9]{64}',r[k])]
  matched_hashes=[byhash[h] for h in hashes if h in byhash]
  if matched_hashes:
   matched=set.intersection(*map(set,matched_hashes))
   candidates=candidates&matched if candidates else matched
  elif hashes and not candidates and not any(src.get(k) for k in STRONG_FIELDS):
   raise ValueError('unknown source hash '+str(hashes))
  if not candidates and not matched_hashes and ident not in byid:
   evidence=[bycontent[k,digest(src[k])] for k in STRONG_FIELDS if src.get(k)]
   if not evidence or not any(src.get(k) for k in ('text','sentence','sentences')):raise ValueError('unknown ID without textual document content '+ident)
   # Some historical linked documents have extra metadata; require at least
   # one exact strong content field, then check every available source field.
   candidates=set.union(*map(set,evidence))
  for k in CONTENT_FIELDS:
   if k in src and src[k] is not None:
    candidates={i for i in candidates if raw[i][1].get(k)==src[k]}
  if sig is not None:candidates={i for i in candidates if digest(sorted(triples(raw[i][1]['relations'])))==sig}
  if not candidates:raise ValueError('no content/gold match '+ident)
  # Multiple distinct source rows are ambiguous, even if they have equal gold.
  if len({digest(raw[i][1]) for i in candidates})!=1:raise ValueError('ambiguous duplicate source identity '+ident)
  remaining=candidates-used
  if not remaining:raise ValueError('duplicate archived prediction '+ident)
  i=min(remaining);used.add(i);canonical,d=raw[i];g=triples(d['relations']);pred=triples(pp)
  records.append(row(canonical,g,pred));cr=cross_sentence(g,pred,d);cs.update(cr);rowcross+=bool(cr)
 if len(used)!=expected:raise ValueError('population coverage mismatch')
 return records,cs,rowcross

HOLDOUT='results/kbs_provider_ab/marag_docred_tuning_v1/variants/asym_16_8_4/holdout_915/predictions.jsonl'
OG_ALIAS='results/kbs_provider_ab/original_ontology_methods_three_shots/docred_causal/ograg/preferred/original_generation/docred_code_alias_fix/predictions_alias_corrected.jsonl'

def holdout_population(repo,pop):
 base=repo/'results/kbs_provider_ab/marag_docred_tuning_v1';protocol=load(base/'protocol.json');lock=load(base/'selected.json')
 if lock.get('winner')!='asym_16_8_4' or lock.get('protocol_sha')!=digest(protocol) or lock.get('tuning_n')!=80:raise ValueError('MARAG winner/protocol lock mismatch')
 shots=protocol['shot_ids'];tune=protocol['tune_ids'];hold=protocol['holdout_ids']
 if [len(shots),len(tune),len(hold)]!=[3,80,915] or len(set(shots+tune+hold))!=998 or set(shots+tune+hold)!=set(pop) or any(len(v)!=1 for v in pop.values()):raise ValueError('MARAG split does not partition unique DocRED dev population')
 ordered=sorted(set(pop)-set(shots),key=lambda d:digest(['marag-docred-tune-v1',42,d]))
 if tune!=ordered[:80] or hold!=ordered[80:]:raise ValueError('MARAG split differs from historical deterministic split')
 return {k:pop[k] for k in hold}

def main_campaign(repo,out,reps,perms,selection):
 candidates=[];errors=[];pops={};valid=defaultdict(list);resources=[];inventory=[];selection=selection or {};v1_fingerprints=load(Path(__file__).with_name('kbs_v1_fingerprints.json'))
 for path,files in discovery(repo):
  cell=classify(path.relative_to(repo));
  if not cell:continue
  model,ds,m=cell;source=str(path.relative_to(repo));is_holdout=source==HOLDOUT;expected=915 if is_holdout else 254 if ds=='eventstoryline' and m=='byokg' else DS[ds]
  population='holdout_915' if is_holdout else 'full_type_254' if expected==254 and ds=='eventstoryline' else 'dev_998' if ds=='docred_causal' else 'all_'+str(expected)
  if files is not None and len(files)!=expected:continue
  meta=dict(model=model,dataset=ds,method=m,source=source,priority=priority(path,cell),population=population)
  try:
   rr=getrows(path,files)
   if len(rr)!=expected:raise ValueError(f'rows {len(rr)}/{expected}')
   pk=(ds,m=='byokg' and ds=='eventstoryline')
   if pk not in pops:pops[pk]=raw_population(repo,ds,m)
   pop=holdout_population(repo,pops[pk]) if is_holdout else pops[pk]
   # Previously selected sources retain the v1 validator and prediction identity.
   if selection.get('/'.join(cell))==source:
    rs,cs,ncs=validate_main(rr,pop,expected);alignment='v1_preserved'
   else:
    rs,cs,ncs=validate_recovered(rr,pop,expected);alignment='strict_content'
   cnt=sum((x['counts'] for x in rs),np.zeros(3,dtype=np.int64));fp=digest(sorted((x['id'],x['gold_sig'],digest(sorted(x['p']))) for x in rs))
   previous=v1_fingerprints.get('/'.join(cell))
   if previous and source==previous['source'] and fp!=previous['prediction_sha']:raise ValueError('v1 source fingerprint changed; refusing silent replacement')
   info=dict(meta,n=len(rs),**metrics(cnt),prediction_sha=fp,logged_f1_percent=expected_f1(cell),alignment=alignment);candidates.append(info);valid[cell].append((info,rs,cs,ncs,usage_fields(rr)))
  except Exception as e:errors.append(dict(meta,error=str(e)))
 print('MAIN candidate sources validated:',len(candidates),'errors:',len(errors),flush=True)
 reports=[];per=[];strata=[];cross=[];groups={};chosen={};selection=selection or {};perdoc=[];dataset_props=[]
 for model,ds,m in itertools.product(MODELS,DS,METHODS):
  cell=(model,ds,m);key='/'.join(cell);opts=valid[cell];status='missing';item=None
  if key in selection:
   selected=[v for v in opts if v[0]['source']==selection[key]]
   if len(selected)==1:item=selected[0]
   else:status='invalid explicit selection'
  elif opts:
   # Exact source policies are based on launcher provenance, not F1 ranking.
   designated=(f'data/processed/{ds}.cot.vllm.jsonl' if model=='gptoss' and m=='cot' else HOLDOUT if cell==('gptoss','docred_causal','marag') else OG_ALIAS if cell==('gptoss','docred_causal','ograg') else None)
   if designated:opts=[v for v in opts if v[0]['source']==designated]
   target=expected_f1(cell);matched=[v for v in opts if target is not None and abs(100*v[0]['f1']-target)<=.006]
   pool=matched if target is not None else opts
   if not pool:status='no candidate agrees with logged final F1; inspect source and scoring'
   else:
    top=max(v[0]['priority'] for v in pool);eligible=[v for v in pool if v[0]['priority']==top]
    if (top>0 or target is not None) and len({v[0]['prediction_sha'] for v in eligible})==1:
     item=sorted(eligible,key=lambda v:(-sum(v[4].get(k+'_covered_rows',0) for k in ('prompt_tokens','completion_tokens','cost','elapsed_seconds')),v[0]['source']))[0]
    else:status='ambiguous; select source from main_candidates.csv'
  if item is None:inventory.append(dict(model=model,dataset=ds,method=m,status=status,candidates=len(opts)));continue
  info,rs,cs,ncs,u=item;chosen[key]=info['source'];meta=dict(model=model,dataset=ds,method=m,source=info['source'],population=info['population'],alignment=info['alignment'],prediction_sha=info['prediction_sha'],scoring_policy='alias_corrected' if info['source']==OG_ALIAS else 'native');s,pr,st,cl=summarize(rs,reps,meta);reports.append(s);per+=pr;strata+=st;groups[cell]=cl;resources.append(dict(meta,**u));inventory.append(dict(meta,status='complete',candidates=len(opts),f1=s['f1']))
  for id,(v,sigs) in sorted(cl.items()):perdoc.append(dict(model=model,dataset=ds,method=m,document_id=id,rows=len(sigs),gold_multiset_sha=digest(sigs),**metrics(v)))
  for k in ('same_sentence_possible','cross_only'):
   vals=[cs[k+'_'+x] for x in ('tp','fp','fn')];cross.append(dict(meta,stratum=k,rows_with_comparable_relations=ncs,**(metrics(vals) if sum(vals) else dict(tp=0,fp=0,fn=0,precision=None,recall=None,f1=None))))
 for ds in DS:
  try:
   pop=pops.get((ds,False)) or raw_population(repo,ds,'baseline');raw=[d for docs in pop.values() for d in docs];gsize=[len(triples(d['relations'])) for d in raw];sent=Counter()
   for d in raw:sent.update(cross_sentence(triples(d['relations']),set(),d))
   dataset_props.append(dict(dataset=ds,n=len(raw),unique_document_ids=len(pop),total_gold=sum(gsize),mean_gold=statistics.mean(gsize),median_gold=statistics.median(gsize),mean_entities=statistics.mean(len(d.get('entities') or {}) for d in raw),mean_text_chars=statistics.mean(len(d.get('text') or '') for d in raw),comparable_gold=sent['cross_only_fn']+sent['same_sentence_possible_fn'],cross_only_gold=sent['cross_only_fn']))
  except Exception as e:dataset_props.append(dict(dataset=ds,error=str(e)))
 comparisons=[]
 for model,ds in itertools.product(MODELS,DS):
  for a,b in itertools.combinations(METHODS,2):
   if (model,ds,a) in groups and (model,ds,b) in groups:comparisons.append(compare(groups[model,ds,a],groups[model,ds,b],reps,perms,dict(model=model,dataset=ds,method_a=a,method_b=b)))
 for ds,m in itertools.product(DS,METHODS):
  if ('gemma',ds,m) in groups and ('gptoss',ds,m) in groups:comparisons.append(compare(groups['gemma',ds,m],groups['gptoss',ds,m],reps,perms,dict(model='gemma-gptoss',dataset=ds,method_a=m,method_b=m)))
 ranking=[]
 for ds in DS:
  a={r['method']:r['f1'] for r in reports if r['model']=='gptoss' and r['dataset']==ds};b={r['method']:r['f1'] for r in reports if r['model']=='gemma' and r['dataset']==ds};common=sorted(set(a)&set(b))
  if len(common)>1:
   def ranks(vals):return np.array([1+sum(y<x for y in vals)+.5*(sum(y==x for y in vals)-1) for x in vals])
   ar,br=ranks([a[m] for m in common]),ranks([b[m] for m in common]);rho=float(np.corrcoef(ar,br)[0,1]) if ar.std()>0 and br.std()>0 else None;ranking.append(dict(dataset=ds,n_methods=len(common),spearman_rho=rho))
 for name,data in [('main_candidates',candidates),('main_candidate_errors',errors),('main_inventory',inventory),('main_metrics',reports),('main_per_relation',per),('main_density',strata),('main_cross_sentence',cross),('main_resources',resources),('main_comparisons',holm(comparisons)),('main_rankings',ranking),('main_per_document',perdoc),('dataset_properties',dataset_props)]:csvout(out/(name+'.csv'),data)
 outjson(out/'selected_sources.json',chosen);print('MAIN selected:',len(reports),'/120',flush=True)
 return reports,inventory

def tables(out,main,supp):
 rows=[]
 for model,m in itertools.product(MODELS,METHODS):
  vals={r['dataset']:r['f1'] for r in main if r['model']==model and r['method']==m};rows.append(dict(model=model,method=m,**{d:round(100*vals[d],4) if d in vals else None for d in DS},mean_f1_percent=round(100*statistics.mean(vals.values()),4) if len(vals)==5 else None))
 csvout(out/'main_table_percent.csv',rows)
 tex=['% Recorded scores; missing cells are not imputed. DocRED GPT-OSS MARAG: 915 holdout; OG-RAG: alias-corrected. ESL BYOKG: 254 full-type rows. Means mix populations.',r'\begin{tabular}{llrrrrrr}',r'\hline',r'Model & Method & ESL & Fin & DocRED & CB & MAVEN & Avg. \\',r'\hline']
 for r in rows:tex.append(' & '.join(str(r[k]).replace('_',r'\_') if k in ('model','method') else f'{r[k]:.2f}' if r[k] is not None else '--' for k in ['model','method',*DS,'mean_f1_percent'])+r' \\')
 tex+= [r'\hline',r'\end{tabular}'];(out/'main_table.tex').write_text('\n'.join(tex))
 try:
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  for model in MODELS:
   fig,ax=plt.subplots(figsize=(9,5));arr=np.array([[next((100*r['f1'] for r in main if r['model']==model and r['method']==m and r['dataset']==d),np.nan) for d in DS] for m in METHODS]);im=ax.imshow(arr,aspect='auto',vmin=0,vmax=100);ax.set_xticks(range(len(DS)),list(DS),rotation=25,ha='right');ax.set_yticks(range(len(METHODS)),METHODS);fig.colorbar(im,ax=ax,label='Micro-F1 (%)');fig.tight_layout();fig.savefig(out/f'main_{model}.pdf');fig.savefig(out/f'main_{model}.png',dpi=180);plt.close(fig)
  for meth in ('ograg','chunk_orag','community_kgrag'):
   fig,ax=plt.subplots(figsize=(7,4));
   for model,ds in itertools.product(MODELS,['eventstoryline','docred_causal','maven_ere']):
    rs=sorted([r for r in supp if r['model']==model and r['dataset']==ds and r['stage']=='k' and r['method']==meth and r['policy']=='historical'],key=lambda x:x['k'])
    if rs:ax.plot([r['k'] for r in rs],[100*r['f1'] for r in rs],marker='o',label=model+' '+ds)
   ax.set(xlabel='Retrieval k',ylabel='Micro-F1 (%)');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/f'k_{meth}.pdf');plt.close(fig)
 except ImportError:print('matplotlib unavailable: CSV and TeX generated; figures skipped')

def selftest():
 assert baseline_parse('```json\n{"P17":[["a","b"]]}\n```',['P17 : country']) is None
 assert baseline_parse(unwrap('```json\n{"P17":[["a","b"]]}\n```'),['P17 : country'])=={'P17 : country':[['a','b']]}
 g={('R','a','b')};a=cluster([row('a',g,g),row('a',g,set()),row('b',g,g)]);b=cluster([row('a',g,set()),row('a',g,set()),row('b',g,g)]);assert len(a)==2;assert compare(a,b,100,100,{})['delta']>0
 assert holm([{'p':.01},{'p':.04}])[0]['p_holm']==.02
 assert classify(Path('results/kbs_gemma_local_v1/triple_3shot_edge_repaired_v3/out4096/docred_causal/triple/local_gemma_generation/predictions.jsonl'))==('gemma','docred_causal','triple')
 assert classify(Path('results/kbs_provider_ab/original_byokg_three_shots/eventstoryline/preferred_original_full_254/predictions.jsonl'))==('gptoss','eventstoryline','byokg')
 pop={'a':[{'relations':{'R':[['a','b']]},'entities':{'a':{'sent_id':0},'b':{'sent_id':1}}}]};rs,cs,n=validate_main([{'document_id':'a','pred_relations':{'R':[['a','b']]}}],pop,1);assert cs['cross_only_tp']==1 and n==1
 for ds in DS:
  assert classify(Path(f'data/processed/{ds}.cot.vllm.jsonl'))==('gptoss',ds,'cot')
 assert classify(Path(HOLDOUT))==('gptoss','docred_causal','marag')
 assert classify(Path(HOLDOUT.replace('holdout_915','tune_80'))) is None
 assert classify(Path('results/kbs_provider_ab/original_notebook_maven_ere_openrouter/preferred_original/original_style_predictions.jsonl'))==('gptoss','maven_ere','growlrag')
 d1={'document_id':'dup','text':'first sentence','relations':{'R':[['a','b']]}};d2=dict(d1,text='second sentence')
 pp={'dup':[d1,d2]};rr=[{'document_id':'kbs-dup:1','source_document':d1,'pred_relations':d1['relations']},{'document_id':'kbs-dup:2','source_document':d2,'pred_relations':{}}]
 rs,_,_=validate_recovered(rr,pp,2);assert len(rs)==2 and all(r['id']=='dup' for r in rs) and sum(int(r['counts'][0]) for r in rs)==1
 for bad in ([{'document_id':'dup','pred_relations':{}},rr[1]], [rr[0],rr[0]], [{'document_id':'kbs-dup:1','pred_relations':{},'gold_relations':d1['relations']},rr[1]]):
  try:validate_recovered(bad,pp,2)
  except ValueError:pass
  else:raise AssertionError('unsafe archival match accepted')
 rs,_,_=validate_recovered([{'doc_sha':digest(d1),'pred_relations':{}},{'doc_sha':digest(d2),'pred_relations':{}}],pp,2);assert len(rs)==2
 import tempfile
 with tempfile.TemporaryDirectory() as td:
  repo=Path(td);base=repo/'results/kbs_provider_ab/marag_docred_tuning_v1';ids=[str(i) for i in range(998)];pp={k:[{'document_id':k,'relations':{}}] for k in ids};shots=ids[:3];ordered=sorted(ids[3:],key=lambda d:digest(['marag-docred-tune-v1',42,d]));protocol=dict(shot_ids=shots,tune_ids=ordered[:80],holdout_ids=ordered[80:]);outjson(base/'protocol.json',protocol);outjson(base/'selected.json',dict(winner='asym_16_8_4',protocol_sha=digest(protocol),tuning_n=80));hp=holdout_population(repo,pp);assert len(hp)==915 and not set(hp)&set(shots+ordered[:80]);outjson(base/'selected.json',dict(winner='wrong',protocol_sha=digest(protocol),tuning_n=80))
  try:holdout_population(repo,pp)
  except ValueError:pass
  else:raise AssertionError('invalid holdout lock accepted')
 print('SELFTEST PASS: original tests + CoT paths, archive identity, duplicate rejection, hash recovery, holdout split/lock')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--out',type=Path,default=Path('results/kbs_offline_stats_v2'));p.add_argument('--stage',choices=['all','supplement','main','selftest'],default='all');p.add_argument('--selection',type=Path);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--permutations',type=int,default=10000);a=p.parse_args()
 if a.stage=='selftest':selftest();return
 repo=a.repo.resolve();out=(repo/a.out).resolve() if not a.out.is_absolute() else a.out.resolve();
 if not out.name.startswith('kbs_offline_stats'):p.error('Use a dedicated kbs_offline_stats* output directory')
 if a.bootstrap<100 or a.permutations<100:p.error('At least 100 resamples required')
 out.mkdir(parents=True,exist_ok=True);mainrs=[];supp=[];errors=[];inv=[]
 if a.stage in ('all','supplement'):supp,errors=supplementary(repo,out,a.bootstrap,a.permutations)
 if a.stage in ('all','main'):mainrs,inv=main_campaign(repo,out,a.bootstrap,a.permutations,load(a.selection) if a.selection else load(Path(__file__).with_name('kbs_v1_selected_sources.json')))
 if a.stage=='all':tables(out,mainrs,supp)
 elif a.stage=='main':tables(out,mainrs,[])
 status={'stage':a.stage,'main_selected':len(mainrs),'main_expected':120 if a.stage!='supplement' else None,'supplement_historical_conditions':sum(r['policy']=='historical' for r in supp),'supplement_expected':246 if a.stage!='main' else None,'supplement_errors':len(errors),'bootstrap_replicates':a.bootstrap,'permutation_replicates':a.permutations,'notes':['Document-ID clustered bootstrap and paired swap tests; Holm correction separately over all main comparisons and all supplementary comparisons.','Pairwise tests use common document IDs with matching gold multisets; same_population marks whether whole populations match.','Native main predictions preserved; supplementary historical metrics plus outer-fence-only ICL rescoring applied to both models.','DocRED GPT-OSS MARAG holdout excludes 80 tuning and three demo documents; comparisons are on matching shared documents and the table is not a uniform-population ranking. DocRED OG-RAG alias-corrected predictions are identified separately.','No automatic reruns; missing resource metrics remain missing. Runtime sums are not parallel wall-clock time.','Historical KG overlap and differing configurations limit interpretation; supplementary historical OG-RAG matcher differs from repaired main Gemma.','Run source selection uses known run paths and, when available, logged final scores as identity fingerprints, never maximizes F1. Verify selected sources and any remaining ambiguities.']}
 outjson(out/'analysis_status.json',status);print(json.dumps(status,indent=2));print('OUTPUT:',out,flush=True)
if __name__=='__main__':main()
