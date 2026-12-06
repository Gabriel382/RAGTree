#!/usr/bin/env python3
"""Recover recorded efficiency metrics from selected KBS runs, entirely offline.
Run from repo root. Does not alter predictions, metrics, or earlier analysis.
Missing/unverifiable fields remain blank. Uses only Python standard library.
"""
import argparse, csv, json, math, hashlib, collections, re
from pathlib import Path

FIELDS=('prompt_tokens','completion_tokens','total_tokens','reasoning_tokens','api_cost_usd','llm_call_seconds','document_elapsed_seconds','retrieval_and_prompt_seconds')
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def digest(x): return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def number(x): return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>=0
def rows(p):
    if p.is_dir():
        files=sorted(p.glob('*/record.json')) or sorted(p.glob('*.json'))
        return [read(f) for f in files]
    if p.suffix=='.jsonl':
        with p.open(encoding='utf-8') as f:return [json.loads(l) for l in f if l.strip()]
    a=read(p)
    if isinstance(a,list):return a
    for k in ('records','predictions','rows','documents'):
        if isinstance(a.get(k),list):return a[k]
    raise ValueError('unsupported file '+str(p))
def did(r):
    return str(r.get('document_id') or r.get('doc_id') or r.get('id') or '')
def pred(r):
    for k in ('pred_relations','predicted_relations','prediction','pred','relations_pred','predictions','predicted'):
        if isinstance(r.get(k),dict):return r[k]
    raise ValueError('no predictions')
def signature(r):
    p=pred(r);d=did(r)
    if not d:raise ValueError('missing document ID')
    t=sorted({(k,a[0],a[1]) for k,v in p.items() if k!='null' and isinstance(v,list) for a in v if isinstance(a,list) and len(a)==2 and all(isinstance(x,str) for x in a)})
    return d,digest(t)
def usage(u):
    if not isinstance(u,dict):return {}
    out={k:u[k] for k in FIELDS[:4] if number(u.get(k))}
    for k in ('completion_tokens_details','output_tokens_details'):
        d=u.get(k) or {}
        if isinstance(d,dict) and number(d.get('reasoning_tokens')):out['reasoning_tokens']=d['reasoning_tokens'];break
    if number(u.get('cost')):out['api_cost_usd']=u['cost']
    return out

def trace_fields(t):
    if not isinstance(t,dict):return {}
    resp=t.get('response') or {};u=t.get('usage')
    if not isinstance(u,dict):u=resp.get('usage') if isinstance(resp,dict) else None
    a=usage(u)
    for k in ('seconds','elapsed_sec','elapsed_seconds'):
        if number(t.get(k)):a['llm_call_seconds']=t[k];break
    return a

def record_fields(r):
    out=usage(r.get('usage'));tr=r.get('traces',r.get('trace'))
    if isinstance(tr,list) and tr:
        ts=[trace_fields(t) for t in tr]
        # Never count an incomplete sequence of calls as a complete document total.
        for k in FIELDS[:6]:
            if all(k in t for t in ts):out[k]=sum(t[k] for t in ts)
    else:
        # A top-level elapsed_seconds in a record is document runtime, not
        # necessarily an LLM request. Only the recorded seconds field in the
        # single-call launchers is treated as request time.
        response=r.get('response') or {}
        if isinstance(response,dict):
            for k,v in usage(response.get('usage')).items():out.setdefault(k,v)
        if number(r.get('seconds')):out['llm_call_seconds']=r['seconds']
    if number(r.get('elapsed_seconds')):out['document_elapsed_seconds']=r['elapsed_seconds']
    if number(r.get('retrieval_and_prompt_seconds')):out['retrieval_and_prompt_seconds']=r['retrieval_and_prompt_seconds']
    if isinstance(r.get('retrieval'),dict) and number(r['retrieval'].get('seconds')):out.setdefault('retrieval_and_prompt_seconds',r['retrieval']['seconds'])
    return out

def matching_records(source,selected):
    """Only same run's checkpoints. Match raw document hashes where available;
    otherwise require unambiguous exact prediction and document identity."""
    if source.is_dir():return selected,str(source),'selected_records'
    # Known layouts: sibling records or rows; eval_N/final/holdout_N one level below run.
    candidates=[source.parent/'records',source.parent/'rows']
    if re.fullmatch(r'(?:eval_\d+|holdout_\d+|final|docred_code_alias_fix)',source.parent.name):
        candidates.extend((source.parent.parent/'records',source.parent.parent/'rows'))
    for path in dict.fromkeys(candidates):
        if not path.is_dir():continue
        rr=rows(path);by=collections.defaultdict(list);byhash=collections.defaultdict(list)
        for r in rr:
            try:by[signature(r)].append(r)
            except ValueError:continue
            for k in ('row_sha','doc_sha','row_hash'):
                h=r.get(k)
                if isinstance(h,str):byhash[did(r),h].append(r)
        matched=[];used=set();alias='alias' in source.name
        for d in selected:
            raw={k:v for k,v in d.items() if k not in ('pred_relations','predicted_relations','prediction','pred','relations_pred','predictions','predicted')}
            h=digest(raw);opts=[]
            for hs in (h,h[:24]):opts.extend(byhash.get((did(d),hs),[]))
            opts=list({id(r):r for r in opts}.values())
            if not alias:opts=[r for r in opts if signature(r)==signature(d)]
            # Alias-only export can have different predictions; only exact source
            # content hash qualifies, never ID-only matching.
            if not opts and not alias:opts=by.get(signature(d),[])
            opts=[r for r in opts if id(r) not in used]
            if len(opts)!=1:break
            matched.append(opts[0]);used.add(id(opts[0]))
        if len(matched)==len(selected):return matched,str(path),'same_run_hash_or_unique_prediction_match'
    return selected,str(source),'selected_export_only'

def engine_calls(source,selected):
    """Exact selected engine run's trace files; keep all-attempt totals separate.
    Recover a document's call metrics only when it has a single successful call.
    Never fold failed attempts or multiple successful generations into final-row totals.
    """
    if source.name!='records' or 'kbs_journal' not in source.parts:return {},None
    path=source.parent/'calls';ids={did(r) for r in selected};groups=collections.defaultdict(list);all_values=collections.defaultdict(list);n=0;bad=0;seen=set()
    if not path.is_dir():return {},None
    for f in sorted(path.glob('*/*.json')):
        t=read(f);d=did(t);resp=t.get('response') or {};ch=resp.get('choices') or []
        if d not in ids:continue
        if resp.get('id'):
            key=resp['id']
            if key in seen:continue
            seen.add(key)
        a=trace_fields(t);n+=1
        for k,v in a.items():all_values[k].append(v)
        if ch and not t.get('error') and not ch[0].get('error') and ch[0].get('finish_reason') not in ('error','abort'):
            groups[d].append(a)
        else:bad+=1
    unique={d:a[0] for d,a in groups.items() if len(a)==1}
    report={'trace_path':str(path),'trace_count':n,'failed_or_unverified_trace_count':bad,'single_success_document_count':len(unique),'multiple_success_document_count':sum(len(v)>1 for v in groups.values())}
    for k in FIELDS[:6]:
        vs=all_values[k];report[k+'_observed_all_attempts']=sum(vs) if vs else '';report[k+'_covered_attempts']=len(vs)
    return unique,report

def writecsv(p,rr):
    fields=list(dict.fromkeys(k for r in rr for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path.cwd());a=p.parse_args();repo=a.repo.resolve();base=repo/'results/kbs_offline_stats_v2';out=repo/'results/kbs_efficiency_recovery';out.mkdir(parents=True,exist_ok=True)
    def csvread(n):
        with (base/n).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
    inventory=csvread('main_inventory.csv');metrics={(r['model'],r['dataset'],r['method']):r for r in csvread('main_metrics.csv')};old={(r['model'],r['dataset'],r['method']):r for r in csvread('main_resources.csv')}
    assert len(inventory)==len(metrics)==len(old)==120 and all(r['status']=='complete' for r in inventory)
    result=[];attempts=[];errors=[]
    for r in inventory:
        cell=tuple(r[k] for k in ('model','dataset','method'));meta={k:r[k] for k in ('model','dataset','method','source','prediction_sha')};source=repo/r['source'];n=int(metrics[cell]['n']);v={'n':n,**meta}
        try:
            selected=rows(source)
            if len(selected)!=n:raise ValueError('selected row count mismatch')
            rr,evidence,match=matching_records(source,selected);v.update(resource_source=str(Path(evidence).relative_to(repo)),match=match)
            calls,report=engine_calls(source,selected)
            if report:attempts.append(dict(meta,**report))
            vals=collections.defaultdict(list)
            for rec in rr:
                fields=record_fields(rec)
                for k,x in calls.get(did(rec),{}).items():fields.setdefault(k,x)
                for k,x in fields.items():vals[k].append(x)
            for k in FIELDS:
                values=vals[k];cnt=len(values);total=sum(values) if values else None
                # Preserve observed metrics from the original verified export if
                # a new path has worse coverage; never add two sources together.
                oldkey={'api_cost_usd':'cost','document_elapsed_seconds':'elapsed_seconds'}.get(k,k)
                suffix='_sum' if k in ('document_elapsed_seconds','retrieval_and_prompt_seconds') else '_observed'
                prev=old[cell];pc=int(prev.get(oldkey+'_covered_rows') or 0);pt=prev.get(oldkey+suffix,'')
                fieldsource='recovered_checkpoint'
                if pc>cnt and pt!='':cnt=pc;total=float(pt);fieldsource='original_analysis'
                v[k+'_covered_rows']=cnt;v[k+'_observed']=total;v[k+'_mean_per_covered_row']=total/cnt if cnt else None;v[k+'_source']=fieldsource if cnt else 'unavailable'
            if any(v[k+'_covered_rows']>n for k in FIELDS):raise ValueError('coverage exceeds selected population')
        except Exception as e:
            errors.append(dict(meta,error=repr(e)));v.update(error=repr(e))
        result.append(v);print('/'.join(cell),'tokens',v.get('prompt_tokens_covered_rows',0),'/',n,'cost',v.get('api_cost_usd_covered_rows',0),'time',v.get('llm_call_seconds_covered_rows',0),'doc_time',v.get('document_elapsed_seconds_covered_rows',0),flush=True)
    writecsv(out/'main_efficiency.csv',result);writecsv(out/'engine_all_attempts.csv',attempts);writecsv(out/'recovery_errors.csv',errors)
    summary={k:{'cells_any':sum(r.get(k+'_covered_rows',0)>0 for r in result),'cells_full':sum(r.get(k+'_covered_rows',0)==r['n'] for r in result),'covered_rows':sum(r.get(k+'_covered_rows',0) for r in result),'expected_rows':sum(r['n'] for r in result)} for k in FIELDS}
    (out/'coverage.json').write_text(json.dumps({'coverage':summary,'errors':len(errors),'notes':['API charges are recorded costs only, not hardware/energy cost. Missing values are not zero.','Call time is cumulative recorded request duration, not parallel wall-clock time. Document elapsed time is separate.','Only selected runs and verified same-run checkpoints; all-attempt engine traces separately.','No inference or network. No prediction changes.']},indent=2)+'\n')
    print(json.dumps(summary,indent=2));print('OUTPUT:',out,flush=True)
if __name__=='__main__':main()
