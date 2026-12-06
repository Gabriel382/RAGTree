#!/usr/bin/env python3
"""Offline population/coverage audit and isolated localhost-only native CoT runner."""
from __future__ import annotations
import argparse, collections, concurrent.futures, hashlib, json, os, sys, time
from pathlib import Path
from urllib import request
ROOT=Path(__file__).resolve().parent
ARCH=ROOT/'kbs_closeout_original'
MODEL='openai/gpt-oss-20b'
SIZES={'eventstoryline':443,'fincausal':967,'docred_causal':998,'causalbank':1080,'maven_ere':3516}

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def filehash(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');os.replace(t,p)
def rows(p):
 with Path(p).open(encoding='utf8') as f:return [json.loads(l) for l in f if l.strip()]
def did(d):return str(d.get('document_id') or d.get('id') or '')
def verify():
 m=read(ARCH/'SHA256_MANIFEST.json')
 for p,h in m.items():
  if filehash(ARCH/p)!=h:raise RuntimeError('Archive mismatch: '+p)
 sys.path.insert(0,str(ARCH));import ragtree
 if not Path(ragtree.__file__).resolve().is_relative_to(ARCH):raise RuntimeError('Wrong ragtree import')
 print(f'ORIGINAL SOURCE VERIFIED: {len(m)} files',flush=True);return digest(m)

def load_pop(repo,cfg,runner,ds):
 path=repo/cfg['datasets']['preprocessed'][ds];typ='dev' if ds=='docred_causal' else 'all'
 pop=[(i,d) for i,d in enumerate(rows(path)) if runner._doc_type_matches(d,typ)]
 if len(pop)!=SIZES[ds] or any(not did(d) or not isinstance(d.get('relations'),dict) for _,d in pop):raise RuntimeError(f'{ds}: unexpected population {len(pop)}')
 return path,pop

def align(preds,pop):
 """Strict 1:1 alignment, never silently resolve repeated document IDs."""
 byid=collections.defaultdict(list)
 for i,d in pop:byid[did(d)].append((i,d))
 matched={};unmatched=[];ambiguous=[]
 for n,p in enumerate(preds):
  if not isinstance(p,dict) or not isinstance(p.get('pred_relations'),dict):raise RuntimeError(f'Prediction row {n} has no pred_relations dictionary')
  if p.get('status') in ('failed','pending','error','running'):raise RuntimeError(f'Prediction row {n} is not completed')
  candidates=byid.get(did(p),[])
  for k in ('type','relations','title','text','sentence','sentences','entities'):
   if k in p:candidates=[(i,d) for i,d in candidates if d.get(k)==p[k]]
  if not candidates:unmatched.append({'row':n,'id':did(p)});continue
  # Only identical gold AND full source rows can be interchangeable.
  if len(candidates)>1 and len({digest(d) for _,d in candidates})!=1:
   ambiguous.append({'row':n,'id':did(p),'indices':[i for i,_ in candidates]});continue
  remaining=[(i,d) for i,d in candidates if i not in matched]
  if not remaining:ambiguous.append({'row':n,'id':did(p),'reason':'duplicate prediction'});continue
  i,d=remaining[0];matched[i]=p['pred_relations']
 return matched,unmatched,ambiguous

def load_preds(path):
 path=Path(path)
 if path.is_file():
  if path.suffix=='.jsonl':return rows(path)
  obj=read(path)
  if isinstance(obj,list):return obj
  if isinstance(obj,dict) and 'pred_relations' in obj:return [obj]
  raise RuntimeError(f'Unsupported prediction JSON: {path}')
 if path.is_dir():
  # Explicit directory of record.json / direct JSON checkpoint files only.
  files=sorted(path.rglob('record.json')) or sorted(path.glob('*.json'))
  result=[]
  for f in files:
   p=read(f)
   if isinstance(p,dict) and p.get('status') in ('failed','pending','error','running'):continue
   elif isinstance(p,dict) and isinstance(p.get('pred_relations'),dict) and did(p):result.append(p)
   else:raise RuntimeError(f'Unknown checkpoint schema: {f}; use exported predictions JSONL')
  if not result:raise RuntimeError(f'No supported prediction records: {path}')
  return result
 raise FileNotFoundError(path)

def score(pop,pred,agg):
 a=agg(ignore_labels={'null'})
 for i,d in pop:
  if i in pred:a.update(gold_relations=d['relations'],pred_relations=pred[i])
 return a.compute_metrics()

def inspect_reports(repo):
 result=[]
 for path in sorted((repo/'results/kbs_journal').glob('*/main_gpt/*/*/*/manifest.json')):
  try:
   m=read(path);j=m.get('job',{});method=j.get('method');ds=j.get('dataset')
   if method not in ('cot','kg_rag') or ds not in SIZES:continue
   q=path.with_name('metrics.json');r=read(q) if q.exists() else {};coverage=r.get('metrics',{}).get('coverage',{})
   rec=path.parent/'records';entry=dict(method=method,dataset=ds,profile=m.get('profile'),run_id=m.get('run_id'),selected=m.get('selected'),reported_status=r.get('status'),reported_successful=coverage.get('successful',r.get('record_count')),reported_expected=coverage.get('expected'),record_files=sum(1 for _ in rec.rglob('*.json')) if rec.is_dir() else None,manifest=str(path),metrics=str(q) if q.exists() else None,arguments=j.get('arguments'))
   result.append(entry)
  except (ValueError,OSError) as exc:print('WARNING metadata',path,exc)
 return result

def audit(repo,cfg,runner,agg,a):
 out=repo/'results/kbs_closeout_local_v1';out.mkdir(parents=True,exist_ok=True)
 reports=inspect_reports(repo)
 for x in reports:print('RUN REPORT (may be stale):',json.dumps(x,ensure_ascii=False))
 _,pop=load_pop(repo,cfg,runner,'eventstoryline');subset=[(i,d) for i,d in pop if d.get('type')=='full']
 if len(subset)!=254:raise RuntimeError(f'Original BYOKG filter expected 254 full rows, got {len(subset)}')
 write(out/'byokg_eventstoryline_population.json',dict(filter='full',n=254,full_n=443,rows=[{'index':i,'document_id':did(d),'row_sha':digest(d)} for i,d in subset]));print('BYOKG ORIGINAL POPULATION VERIFIED: 254/443 rows (type=full)')
 paths=[]
 for root in (repo/'results/kbs_provider_ab',repo/'results/kbs_journal',repo/'data/processed'):
  if not root.exists():continue
  for p in root.rglob('*.jsonl'):
   s=str(p.relative_to(repo)).lower()
   if any(x in s for x in ('eventstoryline','/cot/','.cot.','byokg','/kg_rag/','.kg_rag.')):paths.append(str(p.relative_to(repo)))
 for ds in SIZES:
  p=repo/'data/processed'/f'{ds}.cot.vllm.jsonl'
  if p.is_file():
   try:
    _,pp=load_pop(repo,cfg,runner,ds);matched,bad,amb=align(rows(p),pp);print(f'NATIVE LOCAL COT CANDIDATE {ds}: matched={len(matched)}/{len(pp)} unmatched={len(bad)} ambiguous={len(amb)}; provenance not yet verified: {p}')
   except (ValueError,RuntimeError,OSError) as exc:print('WARNING native candidate:',p,exc)
 print('CANDIDATE PREDICTION FILES (select by protocol, not score):')
 for p in sorted(set(paths)):print(' ',p)
 compare=[]
 if a.byokg:compare.append(('BYOKG-RAG',a.byokg))
 for item in a.compare:
  if '=' not in item:raise RuntimeError('--compare requires NAME=PATH')
  compare.append(tuple(item.split('=',1)))
 results={};ids={i for i,_ in subset}
 for name,path in compare:
  # BYOKG is expected to contain only full rows; other methods may have full 443.
  matched,bad,amb=align(load_preds(path),subset if name=='BYOKG-RAG' else pop)
  if bad or amb:raise RuntimeError(f'{name}: alignment refused: unmatched={bad[:5]} ambiguous={amb[:5]}; export full rows with type, gold and entities')
  if not ids.issubset(matched):raise RuntimeError(f'{name}: missing {len(ids-set(matched))} of the common 254 rows')
  if name=='BYOKG-RAG' and len(matched)!=254:raise RuntimeError('Unexpected BYOKG coverage')
  m=score(subset,matched,agg);results[name]={'source':str(path),'matched_common':254,'metrics':m};print(name,'COMMON 254:',json.dumps(m['micro']))
 write(out/'audit.json',dict(run_reports=reports,candidates=sorted(set(paths)),byokg_population=254,common_scores=results));print('AUDIT COMPLETE:',out/'audit.json')

def local_api(port,path,body=None):
 # No proxy, redirects, provider fallback or non-loopback destination.
 class NoRedirect(request.HTTPRedirectHandler):
  def redirect_request(self,*args,**kwargs):raise RuntimeError('Local endpoint redirect refused')
 opener=request.build_opener(request.ProxyHandler({}),NoRedirect())
 headers={'Content-Type':'application/json','Authorization':'Bearer '+os.getenv('VLLM_API_KEY','dummy')}
 req=request.Request(f'http://127.0.0.1:{port}/v1/{path}',data=None if body is None else json.dumps(body).encode(),headers=headers)
 with opener.open(req,timeout=600) as f:return json.load(f)

def run_cot(repo,cfg,runner,Strategy,agg,archive,a):
 out=repo/'results/kbs_closeout_local_v1'/'cot';out.mkdir(parents=True,exist_ok=True)
 datasets=list(SIZES) if a.datasets=='all' else a.datasets.split(',')
 if any(d not in SIZES for d in datasets):raise RuntimeError('Invalid datasets')
 if a.missing_from and len(datasets)!=1:raise RuntimeError('--missing-from requires one dataset')
 llm=runner._build_llm_config_from_yaml(cfg=cfg,sections=runner.RunnerLLMSections(llm_section='cot',prompt_section='baseline',system_prompt_key='causal_relations'),backend_override='vllm',model_override=None)
 if llm.model!=MODEL:raise RuntimeError('Historical model mismatch')
 if a.execute:
  models=local_api(a.port,'models');matches=[m for m in models.get('data',[]) if m.get('id')==MODEL]
  if len(matches)!=1:raise RuntimeError(f'Local server does not expose {MODEL}: {models}')
  print('LOCAL MODEL VERIFIED:',MODEL,'port',a.port)
  server_info={k:matches[0].get(k) for k in ("id","root","parent","max_model_len") if k in matches[0]}
 else:server_info=None
 import fcntl
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for ds in datasets:
   path,pop=load_pop(repo,cfg,runner,ds);rel=runner._load_docred_rel_info(cfg) if ds=='docred_causal' else None
   if ds=='docred_causal' and not rel:raise RuntimeError('Missing DocRED schema')
   source=None
   if a.missing_from:
    matched,bad,amb=align(load_preds(a.missing_from),pop)
    if bad or amb:raise RuntimeError(f'Cannot verify existing coverage: {bad[:3]} {amb[:3]}')
    source=dict(path=str(Path(a.missing_from).resolve()),matched_indices=sorted(matched),predictions_sha=digest(matched));pop=[(i,d) for i,d in pop if i not in matched]
   target=out/ds/('full' if source is None else 'supplement_'+digest(source)[:12]);identity=dict(archive_sha=archive,runner_sha=filehash(__file__),dataset=ds,input_sha=filehash(path),schema_sha=digest(rel),model=MODEL,backend='local_vllm',endpoint=f'127.0.0.1:{a.port}',server_model_info=server_info,temperature=a.temperature,max_tokens=a.max_tokens,reasoning_effort=a.reasoning_effort,population=[i for i,_ in pop],source=source,shots=0,method='original native two-call CoT')
   chosen=pop if a.sample=='all' else pop[:int(a.sample)]
   print(f'COT {ds}: selected {len(chosen)}/{len(pop)} remaining; original two calls, no ICL examples; output {target}',flush=True)
   if not a.execute:continue
   ip=target/'protocol.json'
   if ip.exists() and read(ip)!=identity:raise RuntimeError('Protocol mismatch: '+str(ip))
   write(ip,identity);protocol=digest(identity)
   class Adapter(Strategy):
    def _init_llm_client(self):return None
    def _call_llm(self,messages):
     n=self.calls;self.calls+=1
     body={'model':MODEL,'messages':messages}
     if a.temperature is not None:body['temperature']=a.temperature
     if a.max_tokens is not None:body['max_tokens']=a.max_tokens
     if a.reasoning_effort is not None:body['reasoning_effort']=a.reasoning_effort
     pp=self.rd/f'call_{n}.json';rq=digest(body)
     if pp.exists():
      r=read(pp)
      if r['request_sha']!=rq or r['protocol_sha']!=protocol:raise RuntimeError('Call checkpoint mismatch')
     else:
      t=time.monotonic();response=local_api(a.port,'chat/completions',body)
      if not response.get('choices') or response['choices'][0].get('error') or response['choices'][0].get('finish_reason')=='error':raise RuntimeError('Local model error')
      r=dict(protocol_sha=protocol,request_sha=rq,request=body,response=response,seconds=time.monotonic()-t);write(pp,r)
     ch=r['response']['choices'][0];answer=(ch.get('message') or {}).get('content') or ''
     if not isinstance(answer,str):raise RuntimeError('Invalid response content')
     self.traces.append(dict(finish_reason=ch.get('finish_reason'),empty=not bool(answer.strip()),usage=r['response'].get('usage') or {},seconds=r['seconds']))
     return answer
   def record_path(i,d):return target/'rows'/f'{i:06d}-{digest(d)[:24]}'/'record.json'
   def get(i,d):
    r=read(record_path(i,d))
    if r['protocol_sha']!=protocol or r['row_sha']!=digest(d) or r['index']!=i or not isinstance(r['pred_relations'],dict):raise RuntimeError('Record identity mismatch')
    return r
   def work(i,d):
    rp=record_path(i,d)
    if rp.exists():return get(i,d)
    s=Adapter(llm);s.rd=rp.parent;s.calls=0;s.traces=[]
    labels=runner._determine_relation_types_for_doc(d,None)
    if rel is not None:labels=runner._augment_docred_relation_types(labels,rel)
    pred=s.predict_relations(d,labels)
    if s.calls!=2 or not isinstance(pred,dict):raise RuntimeError('Unexpected CoT output')
    r=dict(protocol_sha=protocol,row_sha=digest(d),index=i,document_id=did(d),pred_relations=pred,traces=s.traces);write(rp,r);return r
   pending=[(i,d) for i,d in chosen if not record_path(i,d).exists()];print('cached',len(chosen)-len(pending),'pending',len(pending),flush=True)
   for pos in range(0,len(pending),a.batch):
    batch=pending[pos:pos+a.batch];errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
     futures={pool.submit(work,i,d):i for i,d in batch}
     for f in concurrent.futures.as_completed(futures):
      try:f.result()
      except Exception as e:errors.append((futures[f],repr(e)))
    print(f'{ds}: {min(pos+len(batch),len(pending))}/{len(pending)} new rows attempted; errors={len(errors)}',flush=True)
    if errors:write(target/'last_errors.json',errors);raise RuntimeError(f'Resume same command: {errors[:3]}')
   preds={};usage=collections.Counter();diagnostics=collections.Counter();evaldir=target/f'eval_{len(chosen)}';evaldir.mkdir(parents=True,exist_ok=True);tmp=evaldir/'predictions.tmp'
   with tmp.open('w',encoding='utf8') as f:
    for i,d in chosen:
     r=get(i,d);preds[i]=r['pred_relations'];f.write(json.dumps(dict(d,pred_relations=preds[i]),ensure_ascii=False)+'\n')
     for tr in r['traces']:
      diagnostics['calls']+=1;diagnostics['empty']+=tr['empty'];diagnostics['truncated']+=tr['finish_reason']=='length'
      for k,v in tr['usage'].items():
       if isinstance(v,(int,float)):usage[k]+=v
   os.replace(tmp,evaldir/'predictions.jsonl');m=score(chosen,preds,agg);report=dict(dataset=ds,protocol_sha=protocol,n=len(chosen),population=len(pop),supplement_only=source is not None,metrics=m,usage=dict(usage),diagnostics=dict(diagnostics),api_cost_usd=0);write(evaldir/'metrics.json',report);print('COT LOCAL COMPLETE:',ds,json.dumps(m['micro']),evaldir/'metrics.json',flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['audit','cot'],default='audit');p.add_argument('--byokg');p.add_argument('--compare',action='append',default=[]);p.add_argument('--datasets',default='all');p.add_argument('--sample',default='20');p.add_argument('--workers',type=int,default=4);p.add_argument('--batch',type=int,default=16);p.add_argument('--port',type=int,default=8000);p.add_argument('--temperature',type=float);p.add_argument('--max-tokens',type=int);p.add_argument('--reasoning-effort',choices=['low','medium','high']);p.add_argument('--missing-from');p.add_argument('--execute',action='store_true');a=p.parse_args()
 if a.workers<1 or a.batch<1 or not 1<=a.port<=65535 or (a.max_tokens is not None and a.max_tokens<1) or (a.sample!='all' and (not a.sample.isdecimal() or int(a.sample)<1)):p.error('Invalid numeric argument')
 archive=verify();import yaml
 from ragtree.processing.orchestrators import relations_runner as runner
 from ragtree.processing.rag.strategies.chain_of_thought import ChainOfThoughtRelationStrategy
 from ragtree.evaluation.relations.metrics import RelationEvalAggregator
 cfg=yaml.safe_load((ARCH/'configs/default.yaml').read_text(encoding='utf8'));repo=Path.cwd()
 if a.stage=='audit':audit(repo,cfg,runner,RelationEvalAggregator,a)
 else:run_cot(repo,cfg,runner,ChainOfThoughtRelationStrategy,RelationEvalAggregator,archive,a)
if __name__=='__main__':main()
