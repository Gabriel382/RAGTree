#!/usr/bin/env python3
"""Isolated, checkpoint-safe provider A/B for GPT-OSS-20B GrOWL-RAG/FinCausal.

Replays EXACT stored successful DeepInfra request messages (including previously
retrieved ontology context), pinned to OpenRouter CoreWeave. Uses the unmodified
GrOWL-RAG parser + endpoint normalization from the installed RAGTree source.

This isolates inference-provider differences; it does NOT re-execute retrieval.
No source, protocol, checkpoint, manifest, or production DB is modified.
No charges unless --execute is given. Stdlib HTTP, concurrent calls on request.

At repo root:
  python kbs_coreweave_growlrag_fincausal_ab.py --sample 200 --workers 12
  source ~/.config/ragtree/openrouter.env
  python kbs_coreweave_growlrag_fincausal_ab.py --sample 200 --workers 12 --execute
  python kbs_coreweave_growlrag_fincausal_ab.py --sample all --workers 12 --execute
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from urllib import error, request

MODEL = 'openai/gpt-oss-20b'
PROVIDER = 'coreweave'
RUN_ID = '5514d2d9e0c017aebf340361'
ENDPOINT = 'https://openrouter.ai/api/v1/chat/completions'
ALLOW_PARAMS = ('temperature','top_p','max_tokens','max_completion_tokens',
                'reasoning_effort','reasoning','response_format', 'seed', 'stop',
                'frequency_penalty','presence_penalty','top_k')


def json_read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'))


def hash_obj(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()


def digest(doc_id: str):
    return hashlib.sha256(doc_id.encode('utf-8')).hexdigest()[:24]


def triples(obj):
    out=set()
    if not isinstance(obj, dict):return out
    for relation, pairs in obj.items():
        if relation in ('null','NA') or not isinstance(pairs,list):continue
        for pair in pairs:
            if isinstance(pair,(list,tuple)) and len(pair)==2 and all(isinstance(x,str) for x in pair):
                out.add((relation,pair[0],pair[1]))
    return out


def score(rows):
    tp=fp=fn=0
    for gold,pred in rows:
        tp+=len(gold&pred)
        fp+=len(pred-gold)
        fn+=len(gold-pred)
    p=tp/(tp+fp) if tp+fp else 0.
    r=tp/(tp+fn) if tp+fn else 0.
    f=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    return {'tp':tp,'fp':fp,'fn':fn,'precision':round(p,8),
            'recall':round(r,8),'f1':round(f,8)}


def parse_saved_trace(run: Path, doc_id: str):
    # All request contexts are read from immutable saved calls. No prompts or
    # retrieved fragments are reconstructed from the evaluator or gold.
    direct=run/'calls'/digest(doc_id)
    files=sorted(direct.glob('*.json')) if direct.is_dir() else []
    found=[]
    for p in files:
        try:
            d=json_read(p)
            req=d.get('request') or {}
            if (d.get('document_id')==doc_id and not d.get('error') and
                d.get('response') and isinstance(req.get('messages'),list)):
                found.append((d.get('timestamp',0),p,req))
        except (ValueError,OSError):continue
    if not found:
        raise RuntimeError(f'No successful exact archived API trace for {doc_id} in {direct}. '
                           'This run cannot be compared without the saved prompt.')
    _,path,req=max(found,key=lambda x:x[0])
    original=req.get('parameters') or {}
    if not isinstance(original,dict):raise RuntimeError('Invalid saved request parameters')
    if req.get('model') not in ('openrouter/openai/gpt-oss-20b','openai/gpt-oss-20b'):
        raise RuntimeError(f'Unexpected archived model for {doc_id}: {req.get("model")}')
    routed=(original.get('extra_body') or {}).get('provider') or {}
    if routed.get('only') != ['deepinfra']:
        raise RuntimeError(f'Archived provider pin is not DeepInfra for {doc_id}; refusing mismatched replay')
    params={k:original[k] for k in ALLOW_PARAMS if original.get(k) is not None}
    if ('max_tokens' not in params and 'max_completion_tokens' not in params):
        raise RuntimeError(f'Missing archived max_tokens for {doc_id}; cannot assert controlled parity')
    if not params.get('reasoning_effort') and not params.get('reasoning'):
        raise RuntimeError(f'Missing archived reasoning configuration for {doc_id}; cannot assert controlled parity')
    # Do not copy provider pin, credential, timeout, client retry policy or
    # LiteLLM-only extra_body; only provider selection is intentionally changed.
    messages=req['messages']
    body={'model':MODEL,'messages':messages,**params,
          'provider':{'only':[PROVIDER],'allow_fallbacks':False,
                      'require_parameters':True}}
    return body,path


def load_archived(run: Path):
    if not run.is_dir():raise RuntimeError(f'Missing archived experiment: {run}')
    manifest=json_read(run/'manifest.json')
    if manifest.get('run_id')!=RUN_ID or manifest.get('protocol_mode')!='controlled_revision_v2':
        raise RuntimeError('Not the intended frozen GPT / GrOWL-RAG / FinCausal run')
    records={}
    for p in sorted((run/'records').glob('*.json')):
        r=json_read(p)
        if r.get('status')!='done' or r.get('run_id')!=RUN_ID:continue
        doc_id=r.get('document_id')
        if not isinstance(doc_id,str) or not isinstance(r.get('source_document'),dict):
            raise RuntimeError(f'Unexpected saved record {p}')
        if doc_id in records:raise RuntimeError('Duplicate saved document ID '+doc_id)
        records[doc_id]=r
    if len(records)!=967:
        raise RuntimeError(f'Expected 967 complete archival records; found {len(records)}')
    verified=score([(triples(r['source_document'].get('relations')),
                     triples(r.get('pred_relations'))) for r in records.values()])
    if (verified['tp'],verified['fp'],verified['fn'])!=(856,72,73):
        raise RuntimeError(f'Archived scoring does not match the recorded GPT result: {verified}. '
                           'Refusing mismatched A/B test.')
    return records,verified


def call_coreweave(payload, key, timeout: int, retries: int):
    data=canonical(payload).encode('utf-8')
    for attempt in range(retries+1):
        rq=request.Request(ENDPOINT,data=data,method='POST',headers={
            'Authorization':'Bearer '+key,'Content-Type':'application/json',
            'HTTP-Referer':'https://localhost/ragtree-provider-ab',
            'X-Title':'RAGTree provider parity diagnostic'})
        try:
            with request.urlopen(rq,timeout=timeout) as res:
                return json.load(res)
        except error.HTTPError as exc:
            detail=exc.read(1200).decode('utf-8',errors='replace')
            if exc.code in (408,429,500,502,503,504) and attempt<retries:
                time.sleep(min(20,2**attempt*2));continue
            raise RuntimeError(f'HTTP {exc.code}: {detail[:800]}') from exc
        except (TimeoutError, OSError) as exc:
            if attempt<retries:
                time.sleep(min(20,2**attempt*2));continue
            raise RuntimeError(f'Network error: {exc}') from exc
    raise AssertionError('Unreachable')


def extract_content(response):
    choices=response.get('choices') or []
    if not choices:raise RuntimeError('No choices in CoreWeave response')
    message=choices[0].get('message') or {}
    result=message.get('content')
    if isinstance(result,list):
        result='\n'.join(str(p.get('text','')) for p in result if isinstance(p,dict))
    if not isinstance(result,str) or not result.strip():
        raise RuntimeError('Model returned no final-answer content')
    return result


def normalize_with_original_parser(parser, doc, content, labels):
    parsed=parser._extract_json_object(content)
    if not isinstance(parsed,dict):
        return {r:[] for r in labels}, True
    safe=dict(doc)
    safe['_debug']={}
    mapped=parser._normalize_pred_endpoints_to_entity_ids(safe,parsed,labels,keep_debug=False)
    return parser._normalize_relation_dict(mapped,labels), False


def process_one(doc_id, run, records, outdir, key, timeout, retries, parser_cls, execute):
    saved=records[doc_id]
    body,source=parse_saved_trace(run,doc_id)
    label_names=list(saved['pred_relations'])
    if not label_names:raise RuntimeError(f'No saved label schema for {doc_id}')
    req_hash=hash_obj(body)
    target=outdir/(digest(doc_id)+'.json')
    if target.exists():
        old=json_read(target)
        if old.get('document_id')!=doc_id or old.get('request_sha256')!=req_hash:
            raise RuntimeError('Saved probe request differs; refusing to mix runs: '+str(target))
        return old,True
    if not execute:raise RuntimeError('Dry-run must not call process_one')
    received=call_coreweave(body,key,timeout,retries)
    content=extract_content(received)
    parser=parser_cls.__new__(parser_cls)  # NO inference, retrieval or strategy initialization
    newpred,malformed=normalize_with_original_parser(parser,saved['source_document'],content,label_names)
    record={'document_id':doc_id,'model':MODEL,'provider_requested':PROVIDER,
            'request_sha256':req_hash,'source_trace':str(source.relative_to(run)),
            'pred_relations':newpred,'parse_failed':malformed,
            'finish_reason':(received.get('choices') or [{}])[0].get('finish_reason'),
            'generation_id':received.get('id'), 'usage':received.get('usage') or {},
            'created_at':time.time(),'content':content}
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(tmp,target)
    return record,False


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--sample',default='200',help='Number of paired documents (or all = 967)')
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--timeout',type=int,default=150)
    ap.add_argument('--retries',type=int,default=2)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    if not 1<=args.workers<=24 or not 10<=args.timeout<=600 or not 0<=args.retries<=4:
        ap.error('Workers 1..24; timeout 10..600s; retries 0..4')
    if args.sample=='all':n=967
    else:
        try:n=int(args.sample)
        except ValueError:ap.error('--sample must be an integer or all')
    if not 1<=n<=967:ap.error('--sample range 1..967')
    repo=args.repo.resolve();sys.path.insert(0,str(repo))
    run=repo/'results/kbs_journal/openrouter/main_gpt/growlrag/fincausal'/RUN_ID
    records,verified=load_archived(run)
    ids=sorted(records)
    random.Random(args.seed).shuffle(ids)
    selection=ids[:n]
    outdir=repo/'results/kbs_provider_ab'/'coreweave_growlrag_fincausal_seed42'
    outdir.mkdir(parents=True,exist_ok=True)
    # Fail closed on changing sample seed in a shared output directory.
    meta=outdir/'experiment.json'
    metadata={'source_run_id':RUN_ID,'method':'growlrag','dataset':'fincausal',
              'model':MODEL,'provider':'coreweave','seed':args.seed,
              'basis':'exact saved request messages and original strategy parser',
              'warning':'This replays captured retrieval context, not live ontology retrieval.'}
    if meta.exists() and json_read(meta)!=metadata:
        raise RuntimeError('Experiment configuration changed in saved result directory')
    if not meta.exists():meta.write_text(json.dumps(metadata,indent=2)+'\n')
    print(f'ARCHIVE VALIDATED: 967 docs, 856 TP / 72 FP / 73 FN, F1={verified["f1"]*100:.2f}%')
    print(f'COREWEAVE TEST: sample={n}, concurrency={args.workers}, '
          'saved request replay (identical prompts and retrieval context)')
    # Validate requests upfront before making ANY paid calls.
    seen=set(); prepared=[]
    for did in selection:
        body,path=parse_saved_trace(run,did)
        h=hash_obj(body)
        f=outdir/(digest(did)+'.json')
        if f.exists() and (json_read(f).get('document_id')!=did or
                           json_read(f).get('request_sha256')!=h):
            raise RuntimeError('Existing result fingerprint mismatch: '+str(f))
        seen.add(h)
        prepared.append(did)
    print('MATCHED SAVED PROMPTS:',len(prepared),'distinct request payloads:',len(seen))
    print('Output:',outdir)
    if not args.execute:
        print('DRY RUN. No provider requests; no inference charges. Add --execute to run.')
        return 0
    key=os.getenv('OPENROUTER_API_KEY')
    if not key:raise RuntimeError('OPENROUTER_API_KEY is not set. Source your env file.')
    # Import the installed GrOWL implementation only; never replace its parser.
    from ragtree.processing.rag.strategies.growlrag_relations import GrowlRagRelationStrategy
    status={}
    todo=[d for d in selection if not (outdir/(digest(d)+'.json')).exists()]
    print(f'Already saved: {n-len(todo)}; new calls to issue: {len(todo)}')
    failures={}
    def do(did):
        return process_one(did,run,records,outdir,key,args.timeout,args.retries,
                           GrowlRagRelationStrategy,True)
    # Provider compatibility probe using first document BEFORE fanning out.
    if todo:
        first=todo.pop(0)
        try:
            r,_=do(first);status[first]=r
            print('COREWEAVE PRECHECK PASSED: one request accepted, response recorded.')
        except Exception as exc:
            print('COREWEAVE PRECHECK FAILED:',str(exc)[:1100])
            print('No parallel requests launched. Original campaign was not touched.')
            return 2
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(do,d):d for d in todo}
            finished=0
            for future in as_completed(futures):
                did=futures[future];finished+=1
                try:r,_=future.result();status[did]=r
                except Exception as exc:
                    failures[did]=str(exc)
                if finished%25==0 or finished==len(todo):
                    print(f'Progress: {finished}/{len(todo)} new parallel requests, '
                          f'errors={len(failures)}',flush=True)
    for did in selection:
        f=outdir/(digest(did)+'.json')
        if f.exists() and did not in status:status[did]=json_read(f)
    pairs_old=[];pairs_new=[];delta=[];usage={}
    for did in selection:
        if did not in status:continue
        gold=triples(records[did]['source_document'].get('relations'))
        old=triples(records[did].get('pred_relations'))
        new=triples(status[did]['pred_relations'])
        pairs_old.append((gold,old));pairs_new.append((gold,new))
        delta.append({'document_id':did,'same_prediction':old==new,
                      'old_tp':len(gold&old),'new_tp':len(gold&new),
                      'old_fp':len(old-gold),'new_fp':len(new-gold)})
    result={'dataset':'fincausal','method':'growlrag','model':MODEL,
            'source_provider':'deepinfra','target_provider':'coreweave',
            'sample_requested':n,'paired_completed':len(pairs_new),
            'full_reference_f1':0.9912,'full_archived_deepinfra':verified,
            'paired_deepinfra':score(pairs_old),'paired_coreweave':score(pairs_new),
            'changes':sum(not d['same_prediction'] for d in delta),
            'parse_failures':sum(bool(status[d]['parse_failed']) for d in status),
            'failures':failures,
            'interpretation':'Paired provider replay. Does not re-run retrieval; '
                             'compare 99.12% full historical F1 only when 967/967 pairs are complete.'}
    (outdir/'comparison.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    (outdir/'per_document_comparison.json').write_text(json.dumps(delta,indent=2,ensure_ascii=False)+'\n')
    print('\nPAIRED RESULT:',len(pairs_new),'/',n)
    print('DeepInfra same documents: F1={:.2f}%'.format(result['paired_deepinfra']['f1']*100))
    print('CoreWeave same documents: F1={:.2f}%'.format(result['paired_coreweave']['f1']*100))
    print('Paired delta: {:+.2f} percentage points'.format(
          (result['paired_coreweave']['f1']-result['paired_deepinfra']['f1'])*100))
    print('Historical local-vLLM F1: 99.12% (different historical protocol; interpret separately)')
    print('Saved report:',outdir/'comparison.json')
    if failures:
        print(f'RETRYABLE INCOMPLETE: {len(failures)} missing CoreWeave documents; '
              'rerun same command to resume only these calls.')
        return 3
    return 0

if __name__=='__main__':
    raise SystemExit(main())
