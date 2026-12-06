#!/usr/bin/env python3
"""Complete the core efficiency table offline. No model or API calls.
Read previous exports; recover additional same-run checkpoints by document hash
(including KG records without document_id); fill remaining core gaps with labeled
extrapolations. Original observed values are never overwritten.
"""
import argparse, csv, json, math, statistics as st, collections as C
from pathlib import Path
import kbs_recover_efficiency as rec

KEY=('model','dataset','method')
FIELDS=('prompt_tokens','completion_tokens','total_tokens','api_cost_usd','llm_call_seconds')
PRED_KEYS=('pred_relations','predicted_relations','prediction','pred','relations_pred','predictions','predicted')
AGENTS={'simple','arag','marag'}
KG={'byokg','community','triple'}

def readcsv(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def num(x):
    try:
        x=float(x);return x if math.isfinite(x) and x>=0 else None
    except (TypeError,ValueError):return None
def key(r):return tuple(r[k] for k in KEY)
def predhash(r):return rec.digest(rec.pred(r))
def doc_hash(r):return rec.digest({k:v for k,v in r.items() if k not in PRED_KEYS})
def backend(r):
    if r['model']=='gptoss':return 'local' if r['method']=='cot' and '.vllm.jsonl' in r['source'] else 'api'
    return 'hybrid_or_local' if r['method'] in AGENTS else 'local'

def record_paths(source,r,root):
    candidates=[source.parent/'records',source.parent/'rows',source.parent.parent/'records',source.parent.parent/'rows']
    if r['model']=='gptoss' and r['dataset']=='docred_causal' and r['method'] in ('simple','arag'):
        candidates=[root/('results/kbs_provider_ab/original_agentic_3shot_v1/docred_causal/simple/rows' if r['method']=='simple' else 'results/kbs_provider_ab/agentic_docred_final_v1/arag/generation/rows')]
    return list(dict.fromkeys(p for p in candidates if p.is_dir()))

def match_by_content(selected,records,alias=False):
    """Content+prediction multiset; equal duplicate groups are consumed together.
    Alias-only checkpoints: exact content hash, no ID-only or score-based matching.
    """
    expected=C.Counter((doc_hash(r),None if alias else predhash(r)) for r in selected)
    groups=C.defaultdict(list)
    for r in records:
        try:p=None if alias else predhash(r)
        except ValueError:continue
        for h in {r.get(k) for k in ('doc_sha','row_sha','doc_sha256','source_sha256','row_hash')}:
            if isinstance(h,str) and (h,p) in expected:groups[h,p].append(r)
    if any(len(groups[k])!=n for k,n in expected.items()):return None
    result=[r for k in expected for r in groups[k]]
    return result if len(result)==len(selected) and len({id(r) for r in result})==len(result) else None

def report_usage(r,root,metrics):
    # Archived KG launchers write these reports alongside their exact export.
    # The report does not count how many individual usage fields were present,
    # so the aggregate is a lower-confidence reported total, not full coverage.
    source=root/r['source'];path=source.parent/'comparison.json'
    if r['method'] not in KG or not source.is_file() or not path.is_file():return {},''
    j=rec.read(path);n=int(r['n']);export=j.get('prediction_path') or j.get('predictions_path')
    if not export or Path(export).resolve()!=source.resolve() or j.get('sample')!=n or j.get('dataset')!=r['dataset']:return {},''
    overall=j.get('overall') or j.get('all') or {}
    if overall.get('num_docs_seen')!=n or any(overall.get(k)!=int(metrics[k]) for k in ('tp','fp','fn')):return {},''
    u=j.get('observed_usage') or j.get('usage_observed') or {}
    result={k:u[k] for k in FIELDS[:3] if rec.number(u.get(k))}
    if rec.number(u.get('cost')):result['api_cost_usd']=u['cost']
    return result,str(path.relative_to(root))

def try_recover(r,root):
    source=root/r['source'];n=int(r['n'])
    if not source.is_file():return {},''
    selected=rec.rows(source)
    if len(selected)!=n:raise ValueError('Selected population size changed')
    alias='alias' in source.name and r['dataset']=='docred_causal' and r['method'] in ('ograg','simple','arag')
    for p in record_paths(source,r,root):
        matched=match_by_content(selected,rec.rows(p),alias)
        if matched is None:continue
        vals=C.defaultdict(list)
        for d in matched:
            fields=rec.record_fields(d)
            # Original ontology records have no direct duration, but some
            # versions save attempt-level elapsed time. Do not infer it from timestamps.
            for k,v in fields.items():vals[k].append(v)
        return {k:sum(vals[k]) for k in FIELDS if len(vals[k])==n},str(p.relative_to(root))
    return {},''

def median(xs):return st.median(xs) if xs else None

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--exports-only',action='store_true',help='No attempt to read raw checkpoint files; preliminary estimates only');a=p.parse_args();root=a.repo.resolve()
    base=root/'results/kbs_efficiency_recovery';stats=root/'results/kbs_offline_stats_v2';out=root/'results/kbs_efficiency_completed';out.mkdir(parents=True,exist_ok=True)
    inp=readcsv(base/'main_efficiency.csv');inventory={key(r):r for r in readcsv(stats/'main_inventory.csv')};assert len(inp)==len(inventory)==120 and len({key(r) for r in inp})==120
    metrics={key(r):r for r in readcsv(stats/'main_metrics.csv')};assert len(metrics)==120
    records={};errors=[]
    for r in inp:
        i=inventory[key(r)];assert i['status']=='complete' and i['source']==r['source'] and i['prediction_sha']==r['prediction_sha']
        n=int(r['n']);v={k:r[k] for k in (*KEY,'source','prediction_sha')};v.update(n=n,backend=backend(r))
        extra={};path='';reported={};reportpath=''
        if not a.exports_only and any(int(r[k+'_covered_rows'])<n for k in FIELDS):
            try:
                extra,path=try_recover(r,root)
                reported,reportpath=report_usage(r,root,metrics[key(r)])
            except Exception as e:errors.append(dict(zip(KEY,key(r)),error=repr(e)))
        for f in FIELDS:
            val=num(r[f+'_observed']);covered=int(r[f+'_covered_rows']);assert 0<=covered<=n
            v[f+'_observed_sum']=val;v[f+'_observed_n']=covered
            if covered==n and val is not None:v[f]=val/n;v[f+'_status']='observed';v[f+'_basis']=r[f+'_source']
            elif f in extra:v[f]=extra[f]/n;v[f+'_status']='recovered';v[f+'_basis']=path
            elif f in reported:v[f]=reported[f]/n;v[f+'_status']='reported_coverage_unknown';v[f+'_basis']=reportpath+'; report aggregate divided by documents; individual field coverage unknown'
            else:v[f]=None;v[f+'_status']='missing';v[f+'_basis']=''
        if v['api_cost_usd'] is None and v['backend']=='local':
            v['api_cost_usd']=0.;v['api_cost_usd_status']='local_no_api_charge';v['api_cost_usd_basis']='verified local inference configuration; excludes hardware and electricity'
        records[key(r)]=v
    # Supplementary local reference measurements; use only the original k=3
    # CommunityRAG condition and matched standard-k conditions for other methods.
    supp=[]
    for s in readcsv(stats/'supplement_resources.csv'):
        if s['stage']!='k' or (s['method'],num(s['k'])) not in {('community_kgrag',3),('ograg',6),('chunk_orag',12)}:continue
        m={'community_kgrag':'community'}.get(s['method'],s['method']);q=dict(model=s['model'],dataset=s['dataset'],method=m,backend='local')
        for f in FIELDS:
            if f=='api_cost_usd':q[f]=None;continue
            col='elapsed_seconds_sum' if f=='llm_call_seconds' else f+'_observed';nc='elapsed_seconds_covered_rows' if f=='llm_call_seconds' else f+'_covered_rows';v=num(s.get(col));n=num(s.get(nc));q[f]=v/n if v is not None and n else None
        supp.append(q)
    def observed(r,f):return r[f] is not None and r[f+'_status'] in ('observed','recovered')
    # Freeze donor observations so estimates are never recycled as observations.
    observed_rows=[dict(v) for v in records.values()];obs_by={key(r):r for r in observed_rows}
    def baseline(model,d,f):
        r=obs_by.get((model,d,'baseline'));return r[f] if r and observed(r,f) and r[f]>0 else None
    def estimate_tokens(r,f):
        model,d,m=key(r);other='gemma' if model=='gptoss' else 'gptoss'
        if r['total_tokens'] is not None:
            counterpart='completion_tokens' if f=='prompt_tokens' else 'prompt_tokens'
            if r[counterpart] is not None and r['total_tokens']>=r[counterpart]:return r['total_tokens']-r[counterpart],'derived from available token totals','derived'
        s=[x[f] for x in supp if x['model']==model and x['dataset']==d and x['method']==m and x[f] is not None]
        if s and r['backend']=='local':return median(s),'local supplementary same dataset/method, original k','estimated_sample'
        donors=[];b=baseline(model,d,f)
        for x in observed_rows:
            if x['model']==model and x['method']==m and x['backend']==r['backend'] and observed(x,f):
                b0=baseline(model,x['dataset'],f)
                if b and b0:donors.append(x[f]*b/b0)
        if donors:return median(donors),'same model/method across datasets, scaled by baseline token means','estimated_cross_dataset'
        otherrow=obs_by.get((other,d,m))
        # Cross-backbone CoT estimate: ratios from paired local supplementary
        # methods on the same dataset (or pooled if no such dataset).
        if m=='cot' and otherrow and observed(otherrow,f):
            ratios=[];pool=[]
            for x in supp:
                if x['model']!=model or not x[f]:continue
                y=next((y for y in supp if y['model']==other and y['dataset']==x['dataset'] and y['method']==x['method'] and y[f]),None)
                if y:
                    pool.append(x[f]/y[f]);
                    if x['dataset']==d:ratios.append(x[f]/y[f])
            if ratios or pool:return otherrow[f]*median(ratios or pool),'other backbone CoT, scaled by paired local supplementary token ratios','estimated_cross_model'
        if s:return median(s),'local supplementary same dataset/method; transport differs','estimated_proxy'
        if m in KG:
            ds=[x[f] for x in observed_rows if x['model']==model and x['dataset']==d and x['method'] in KG and observed(x,f)]
            if ds:return median(ds),'same model/dataset, other KG-RAG methods','estimated_proxy'
            ds=[x[f] for x in supp if x['model']==model and x['dataset']==d and x['method']=='community' and x[f] is not None]
            if ds:return median(ds),'CommunityRAG supplementary proxy for KG family','estimated_proxy'
        if b is not None and m=='cot':return 2*b,'two-call baseline-token heuristic; low confidence','estimated_proxy'
        ds=[x[f] for x in observed_rows if x['model']==model and x['dataset']==d and x['method'] in ('icl','growlrag','ograg','chunk_orag') and observed(x,f)]
        if ds:return median(ds),'same model/dataset, related prompting/retrieval methods; low confidence','estimated_proxy'
        return None,'no defensible reference','missing'
    for r in records.values():
        for f in ('prompt_tokens','completion_tokens'):
            if r[f] is None:r[f],r[f+'_basis'],r[f+'_status']=estimate_tokens(r,f)
        if r['total_tokens'] is None and all(r[f] is not None for f in ('prompt_tokens','completion_tokens')):
            r['total_tokens']=r['prompt_tokens']+r['completion_tokens'];r['total_tokens_status']='estimated_sum' if any(r[f+'_status'].startswith('estimated') for f in ('prompt_tokens','completion_tokens')) else 'derived_sum';r['total_tokens_basis']='input + completion tokens'
    # Rate extrapolation using 3 closest token compositions. Rates are historical
    # observed cost or cumulative call latency, never current prices or wall clock.
    time_donors=[x for x in observed_rows if observed(x,'llm_call_seconds') and observed(x,'total_tokens') and x['total_tokens']>0]+[x for x in supp if x['llm_call_seconds'] is not None and x['total_tokens']]
    cost_donors=[x for x in observed_rows if observed(x,'api_cost_usd') and x['api_cost_usd']>0 and observed(x,'total_tokens') and x['total_tokens']>0]
    for r in records.values():
        for f,all_donors in [('api_cost_usd',cost_donors),('llm_call_seconds',time_donors)]:
            if r[f] is not None or not r['total_tokens']:continue
            pool=[x for x in all_donors if x['model']==r['model'] and x['backend']==r['backend']]
            # Prefer the same method when observed, otherwise similar families.
            same=[x for x in pool if x['method']==r['method']]
            family=[x for x in pool if (x['method'] in AGENTS)==(r['method'] in AGENTS)]
            pool=same or family or pool
            if not pool:continue
            def distance(x):
                return sum(abs(math.log((x.get(k) or 1)/(r.get(k) or 1))) for k in ('prompt_tokens','completion_tokens'))
            chosen=sorted(pool,key=distance)[:3]
            rates=[x[f]/x['total_tokens'] for x in chosen];r[f]=median(rates)*r['total_tokens'];r[f+'_status']='estimated_rate';r[f+'_basis']='median historical '+('USD' if f=='api_cost_usd' else 'cumulative call seconds')+'/token, '+str(len(chosen))+' nearest '+r['model']+'/'+r['backend']+' donor(s): '+','.join(x['dataset']+'/'+x['method'] for x in chosen)
    rows=[]
    for r in records.values():
        v={k:r[k] for k in (*KEY,'n','source','prediction_sha','backend')}
        for f in FIELDS:
            for suffix in ('_observed_sum','_observed_n','_status','_basis'):v[f+suffix]=r[f+suffix]
            v[f+'_per_document']=r[f];v[f+'_total']=r[f]*r['n'] if r[f] is not None else None
        rows.append(v)
    rec.writecsv(out/'main_efficiency_completed.csv',rows);rec.writecsv(out/'recovery_errors.csv',errors)
    coverage={f:dict(C.Counter(r[f+'_status'] for r in records.values())) for f in FIELDS}
    summary={'coverage':coverage,'recovery_errors':len(errors),'notes':['Observed values retained. Estimates are model-based extrapolations, not measured resources or new experiments.','Cost is historical estimated API charges only; local zero excludes hardware and electricity.','Time means cumulative LLM request latency per document; estimates depend on provider/load/concurrency. Not parallel campaign wall time.','Separate prompt/completion/total estimates; reasoning, document elapsed and retrieval-only time are not extrapolated.','Same-run content/prediction checkpoint matches preferred; exact KG report sums have unknown per-field coverage when checkpoints are unavailable. Cross-method proxies are low-confidence; use observed-only data for statistical claims.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));print('OUTPUT:',out)
if __name__=='__main__':main()
