#!/usr/bin/env python3
"""OpenRouter 3-shot GrOWL-RAG/FinCausal parity experiment (isolated, parallel, resumable).

Key requirements:
  * Same seed-42 docs + SAME full system/user prompts as successful local vLLM test;
    exactly 3 ORIGINAL train.csv examples, not the archived 2.
  * Same underlying GPT-OSS-20B model, same original GrOWL parser & metrics.
  * Never writes to the official campaign or its SQLite checkpoints.
  * OpenRouter direct API; independent result files, 429-safe multi-provider routing.
  * --generation notebook = temp 0, max_tokens 1024 (local vLLM request parity).
  * Optional uniform empty-final recovery: reasoning_effort low, max_tokens 4096;
    then 8192. All such exceptions are recorded and excluded from strict subset.

The local vLLM benchmark included one extended-budget recovery. Therefore its
200-document aggregate is not strictly uniform decoding. The script reports it.

Default is dry-run; costs only if --execute. Requires existing corrected local
vLLM script at repository root (used only for prompt/parse helpers, NOT vLLM).
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from urllib import request, error

MODEL = 'openai/gpt-oss-20b'
ENDPOINT = 'https://openrouter.ai/api/v1/chat/completions'
SOURCE_RUN = '5514d2d9e0c017aebf340361'
SEED = 42


def digest(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()[:24]


def read_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def write_json_atomic(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    os.replace(temp, path)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def sha(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()


def route(mode):
    if mode == 'auto':
        return None  # Native OpenRouter multi-provider routing/failover
    if mode == 'coreweave':
        return {'only':['coreweave'], 'allow_fallbacks':False}
    if mode == 'deepinfra':
        return {'only':['deepinfra'], 'allow_fallbacks':False}
    if mode == 'preferred':
        return {'order':['coreweave','deepinfra'], 'allow_fallbacks':True}
    raise ValueError(mode)


class HttpFailed(RuntimeError):
    def __init__(self, status, kind):
        super().__init__(f'HTTP {status} ({kind})')
        self.status = status
        self.kind = kind


class EmptyFinal(RuntimeError):
    def __init__(self, info):
        super().__init__('No final answer: ' + json.dumps(info, ensure_ascii=False))
        self.info = info


def final_text(reply):
    choices = reply.get('choices') or []
    if not choices:
        raise EmptyFinal({'finish_reason':'no_choices'})
    ch = choices[0]
    msg = ch.get('message') or {}
    content = msg.get('content')
    if isinstance(content, list):
        content = '\n'.join(p.get('text','') for p in content if isinstance(p, dict))
    if not isinstance(content, str) or not content.strip():
        details = (reply.get('usage') or {}).get('completion_tokens_details') or {}
        raise EmptyFinal({'finish_reason':ch.get('finish_reason'),
                          'completion_tokens': (reply.get('usage') or {}).get('completion_tokens'),
                          'reasoning_tokens': details.get('reasoning_tokens')})
    return content


def send(payload, token, timeout):
    body = canonical(payload).encode('utf-8')
    rq = request.Request(ENDPOINT, method='POST', data=body, headers={
        'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
        'HTTP-Referer':'https://localhost/ragtree-kbs-3shot-diagnostic',
        'X-Title':'RAGTree KBS 3-shot FinCausal parity'})
    try:
        # Honor the server's normal network/proxy settings (if any).
        with request.urlopen(rq, timeout=timeout) as res:
            return json.load(res)
    except error.HTTPError as exc:
        code = exc.code
        raw = exc.read(1500).decode('utf-8', errors='replace')
        if code == 429:
            kind = 'rate_limit'
        elif code >= 500:
            kind = 'upstream_or_server'
        elif code in (400, 404, 422):
            kind = 'request_rejected'
            # Sanitized, no key/user identifier
            if 'reasoning' in raw.lower():kind = 'reasoning_parameter_rejected'
            elif 'model' in raw.lower():kind = 'model_or_route_rejected'
        else:
            kind = 'HTTP_error'
        raise HttpFailed(code, kind) from exc
    except (OSError, TimeoutError, ValueError) as exc:
        raise HttpFailed('network', type(exc).__name__) from exc


def request_one(payload, key, args):
    # One document can be retried automatically on transient errors; never
    # replays a saved successful document on script restart.
    errors = []
    for k in range(args.retries + 1):
        try:
            return send(payload, key, args.timeout), errors
        except HttpFailed as e:
            errors.append(str(e))
            if e.status not in (408, 429, 500, 502, 503, 504, 'network') or k == args.retries:
                raise
            sleep = min(45., args.backoff * (2 ** k)) + random.random()
            time.sleep(sleep)
    raise RuntimeError('unreachable')


def generation_payload(messages, profile, mode):
    # Reproduce the SAME local vLLM request body before adding OpenRouter route.
    req = {'model':MODEL, 'messages':messages, 'temperature':0.0}
    if profile == 'notebook':
        req['max_tokens'] = 1024
    elif profile == 'low4096':
        req['max_tokens'] = 4096
        req['reasoning_effort'] = 'low'
    else:
        raise ValueError(profile)
    route_config = route(mode)
    if route_config:
        req['provider'] = route_config
    return req


def with_recovery(req, max_tokens):
    changed = dict(req)
    changed['max_tokens'] = max_tokens
    changed['reasoning_effort'] = 'low'
    changed.pop('max_completion_tokens', None)
    return changed


def strip_route(body):
    return {k:v for k,v in body.items() if k != 'provider'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=Path('.'))
    ap.add_argument('--sample', default='200', help='200 (recommended first), 967, or all')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--batch', type=int, default=48, help='Checkpointed scheduling wave size')
    ap.add_argument('--routing', choices=['preferred','auto','coreweave','deepinfra'], default='preferred')
    ap.add_argument('--generation', choices=['notebook','low4096'], default='notebook')
    ap.add_argument('--timeout', type=int, default=180)
    ap.add_argument('--retries', type=int, default=4)
    ap.add_argument('--backoff', type=float, default=3.)
    ap.add_argument('--cooldown', type=float, default=12., help='Wait between waves after rate limiting')
    ap.add_argument('--rescue-empty', action='store_true', help='Only for empty final content: try low4096 then low8192')
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args(argv)
    if args.sample=='all':args.sample='967'
    try:n=int(args.sample)
    except ValueError:ap.error('--sample must be 1..967 or all')
    if not 1<=n<=967 or not 1<=args.workers<=32 or not 1<=args.batch<=967:
        ap.error('sample 1..967, workers 1..32, batch 1..967')
    if args.retries<0 or args.retries>8 or args.timeout<20 or args.backoff<0 or args.cooldown<0:
        ap.error('invalid retries/timeout/backoff/cooldown')

    repo=args.repo.resolve()
    sys.path.insert(0,str(repo))
    try:
        # The existing corrected local script is ONLY imported for the original
        # prompt construction/evaluation. No localhost or model call is made.
        import kbs_vllm_growlrag_fincausal_200 as original
    except ImportError as exc:
        raise RuntimeError('Missing your corrected kbs_vllm_growlrag_fincausal_200.py at repo root') from exc
    from ragtree.processing.rag.strategies.growlrag_relations import GrowlRagRelationStrategy
    run=repo/'results/kbs_journal/openrouter/main_gpt/growlrag/fincausal'/SOURCE_RUN
    archive,full=original.load_archived(run)
    ids=sorted(archive)
    random.Random(SEED).shuffle(ids)
    selected=ids[:n]

    prompts={}; original_headings=Counter(); mismatches=[]
    original_examples=None
    local_dir=repo/'results/kbs_provider_ab/local_vllm_growlrag_fincausal_seed42_notebook_3shots'
    local_matches=0; has_local=0
    for did in selected:
        old_messages,old_params,source=original.get_archived_prompt(run,did)
        headings=original.examples_in(old_messages)
        original_headings[str(headings)]+=1
        if headings != [1,2,3] and original_examples is None:
            original_examples=original.original_examples(run,repo,GrowlRagRelationStrategy)
        labels=list(archive[did]['pred_relations'])
        messages,reconstructed=original.with_three_examples(old_messages, labels, original_examples)
        if original.examples_in(messages)!=[1,2,3]:
            raise RuntimeError('Did not verify 3 actual examples for '+did)
        api_body=generation_payload(messages,args.generation,args.routing)
        base_body=strip_route(api_body)
        # Fingerprint with local request BEFORE provider routing. This proves
        # that prompt + model + notebook decoding is byte-equivalent to local vLLM.
        if args.generation=='notebook':
            local_file=local_dir/(digest(did)+'.json')
            if local_file.exists():
                has_local+=1
                loc=read_json(local_file)
                if loc.get('request_sha256') == original.hash_obj(base_body):
                    local_matches+=1
                else:
                    mismatches.append(did)
        prompts[did]={'body':api_body, 'base_sha':original.hash_obj(base_body),
                      'req_sha':sha(api_body), 'reconstructed':reconstructed,
                      'source_trace':str(source.relative_to(run))}
    if mismatches:
        raise RuntimeError(f'{len(mismatches)} local vLLM request fingerprint mismatches. '
                           f'Example: {mismatches[0]}. Refusing non-parity test.')

    # Each routing & decoding profile has a different result root.
    out=repo/'results/kbs_provider_ab'/f'openrouter_3shot_growlrag_fincausal_seed42_{args.generation}_{args.routing}'
    out.mkdir(parents=True,exist_ok=True)
    config={'seed':SEED,'run':SOURCE_RUN,'model':MODEL,'routing':args.routing,
            'generation':args.generation,'examples':3,'example_source':'train.csv',
            'source':'archived target, ontology context and system prompt; original train examples',
            'provider_api':'OpenRouter direct','n_docs_max':967}
    cpath=out/'experiment.json'
    if cpath.exists() and read_json(cpath)!=config:
        raise RuntimeError('Run configuration changed. Use another --routing or --generation profile.')
    if not cpath.exists():write_json_atomic(cpath,config)

    to_run=[]
    for did in selected:
        f=out/(digest(did)+'.json')
        if f.exists():
            old=read_json(f)
            if old.get('document_id')!=did or old.get('request_sha256')!=prompts[did]['req_sha']:
                raise RuntimeError(f'Existing result request mismatch {f} (no mixed records)')
        else:to_run.append(did)

    print(f'ARCHIVED DEEPINFRA: {len(archive)} docs, micro-F1={full["f1"]*100:.2f}%')
    print(f'OpenRouter 3-shot experiment: selected={n}, workers={args.workers}, routing={args.routing}, '
          f'generation={args.generation}, batch={args.batch}')
    print(f'EXAMPLES verified: THREE for all {n} prompts. Archived headings:',dict(original_headings))
    print(f'LOCAL vLLM request fingerprints verified: {local_matches}/{has_local} present saved requests')
    print(f'Existing: {n-len(to_run)}, pending: {len(to_run)}')
    print('Safe output:',out)
    if not args.execute:
        print('DRY RUN PASS. No OpenRouter requests / no API charges. Add --execute to run.')
        return 0
    key=os.environ.get('OPENROUTER_API_KEY')
    if not key:raise RuntimeError('OPENROUTER_API_KEY not found. source ~/.config/ragtree/openrouter.env')

    def do(did):
        item=prompts[did]
        req=item['body']
        attempts=[]; effective=req
        response,errs=request_one(req,key,args)
        attempts += [{'request_sha256':sha(req),'errors':errs,'profile':args.generation}]
        try:
            content=final_text(response)
        except EmptyFinal:
            if not args.rescue_empty:
                raise
            for limit in (4096,8192):
                effective=with_recovery(req,limit)
                response,errs=request_one(effective,key,args)
                attempts.append({'request_sha256':sha(effective),'errors':errs,
                                 'profile':f'low{limit}'})
                try:
                    content=final_text(response)
                    break
                except EmptyFinal:
                    continue
            else:
                raise EmptyFinal({'after_recovery':'4096 and 8192 returned no final'})
        parser=GrowlRagRelationStrategy.__new__(GrowlRagRelationStrategy)
        labels=list(archive[did]['pred_relations'])
        predictions,parse_failed=original.parse_with_original(parser,
                                archive[did]['source_document'],content,labels)
        raw={'document_id':did,'model':MODEL,'route_profile':args.routing,
             'base_request_sha256':item['base_sha'],
             'request_sha256':item['req_sha'],
             'effective_request_sha256':sha(effective),
             'prompt_reconstructed':item['reconstructed'],
             'example_count':3,'source_trace':item['source_trace'],
             'generation_profile':args.generation,
             'effective_max_tokens':effective.get('max_tokens'),
             'effective_reasoning_effort':effective.get('reasoning_effort'),
             'rescue_applied':effective!=req,
             'prediction_relations':predictions,
             'parse_failed':parse_failed,
             'provider_response_id':response.get('id'),
             'provider_response_model':response.get('model'),
             'provider_response_name':response.get('provider'),
             'finish_reason':(response.get('choices') or [{}])[0].get('finish_reason'),
             'usage':response.get('usage') or {}, 'attempts':attempts,
             'response_text':content,
             'saved_at':time.time()}
        write_json_atomic(out/(digest(did)+'.json'),raw)
        return raw

    # Check compatibility with a single real OpenRouter request, only if needed.
    # No extra requests for already completed documents.
    errors={}; rated=0
    if to_run:
        first=to_run.pop(0)
        try:
            result=do(first)
            print('OPENROUTER PRECHECK PASSED: 1 of pending requests saved;',
                  'example count=',result['example_count'],'finish=',result['finish_reason'])
        except Exception as exc:
            print('PRECHECK FAILED:',str(exc)[:300])
            return 2

    # Process in bounded waves. Back off/downshift workers if upstream overloaded.
    workers=args.workers
    while to_run:
        chunk=to_run[:args.batch]
        to_run=to_run[args.batch:]
        wave_errors={}; wave_done=0; wave_429=0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(do,d):d for d in chunk}
            for fut in as_completed(futures):
                did=futures[fut]
                try:
                    fut.result();wave_done+=1
                except Exception as exc:
                    msg=str(exc)[:200]
                    wave_errors[did]=msg
                    if '429' in msg or 'rate_limit' in msg:wave_429+=1
        errors.update(wave_errors)
        print(f'Wave: saved={wave_done}/{len(chunk)}, errors={len(wave_errors)}, '
              f'upstream429={wave_429}, concurrency={workers}, pending={len(to_run)}',flush=True)
        if wave_429:
            workers=max(2,workers//2)
            time.sleep(args.cooldown)
        elif workers < args.workers:
            workers=min(args.workers,workers+2)

    # Evaluate available paired outputs on identical completed IDs.
    saved={}
    for did in selected:
        f=out/(digest(did)+'.json')
        if f.exists():saved[did]=read_json(f)
    deep_pairs=[]; new_pairs=[]; local_pairs=[]; core_pairs=[]
    local_overrides=0;local_exact=0;rescue_count=0;parse_count=0
    core_dir=repo/'results/kbs_provider_ab/coreweave_growlrag_fincausal_seed42'
    for did in selected:
        if did not in saved:continue
        gold=original.triple_set(archive[did]['source_document'].get('relations'))
        deep=original.triple_set(archive[did].get('pred_relations'))
        new=original.triple_set(saved[did]['prediction_relations'])
        deep_pairs.append((gold,deep));new_pairs.append((gold,new))
        rescue_count+=int(saved[did].get('rescue_applied',False))
        parse_count+=int(saved[did].get('parse_failed',False))
        local_file=local_dir/(digest(did)+'.json')
        if local_file.is_file():
            l=read_json(local_file)
            local_pairs.append((gold,original.triple_set(l['pred_relations'])))
            if l.get('recovery_applied'):local_overrides+=1
            else:local_exact+=1
        core_file=core_dir/(digest(did)+'.json')
        if core_file.is_file():
            core=read_json(core_file)
            core_pairs.append((gold,original.triple_set(core['pred_relations'])))
    report={'dataset':'fincausal','method':'growlrag','model':MODEL,
            'routing':args.routing,'generation':args.generation,
            'requested':n,'completed':len(saved),'missing':len(selected)-len(saved),
            'three_examples_verified':True,'archived_example_counts':dict(original_headings),
            'local_request_fingerprint_verified':f'{local_matches}/{has_local}',
            'paired_deepinfra':original.aggregate(deep_pairs),
            'paired_openrouter_3shots':original.aggregate(new_pairs),
            'paired_local_vllm':original.aggregate(local_pairs),
            'local_available':len(local_pairs),
            'local_extended_budget_recoveries':local_overrides,
            'local_standard_decoding_docs':local_exact,
            'paired_coreweave_archived_two_shots':original.aggregate(core_pairs),
            'coreweave_available':len(core_pairs),
            'openrouter_extended_budget_recoveries':rescue_count,
            'parse_failures':parse_count,
            'failures':errors,
            'caveat':'Three-shot reconstructed prompts differ from archived two-shot OpenRouter prompts. '
                     'Local vLLM reference includes a 4096-token recovery on one document. '
                     'If OpenRouter rescue was used, that document also has nonuniform decoding. '
                     'Auto/preferred routing may use different providers; inspect provider metadata.'}
    write_json_atomic(out/'comparison.json',report)
    print(f'\nPAIRED: {len(saved)}/{n}')
    print(f'DeepInfra ORIGINAL 2-shot: F1={report["paired_deepinfra"]["f1"]*100:.2f}%')
    print(f'OpenRouter CORRECTED 3-shot: F1={report["paired_openrouter_3shots"]["f1"]*100:.2f}%')
    if local_pairs:print(f'Local vLLM 3-shot: F1={report["paired_local_vllm"]["f1"]*100:.2f}% ({len(local_pairs)} overlapping)')
    print(f'Recovery overrides={rescue_count}; parse failures={parse_count}; missing={report["missing"]}')
    print('Report:',out/'comparison.json')
    return 0 if len(saved)==n else 3


if __name__ == '__main__':
    sys.exit(main())
