#!/usr/bin/env python3
"""OpenRouter GrOWL-RAG/EventStoryLine (443 documents), 3 original demonstrations (isolated, parallel, resumable).

Key requirements:
  * Same archived target documents, system prompts and OWL context;
    3 REAL EventStoryLine examples held out of evaluation to prevent gold leakage.
    Scores the remaining 440/443 documents with both old and new predictions.
  * Same GPT-OSS-20B backbone, original GrOWL parser and micro-F1 scoring.
  * Never writes to the official campaign or its SQLite checkpoints.
  * OpenRouter direct API; independent result files, 429-safe multi-provider routing.
  * --generation notebook = temperature 0, max_tokens 1024 (notebook-style).
  * Optional empty-final recovery: reasoning_effort low, max_tokens 4096, then
    8192. All such exceptions are recorded separately in the report.

This EventStoryLine test has no pre-existing local-vLLM reference; it
reports the corrected OpenRouter run against the saved 443-document baseline.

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
SOURCE_RUN = '465ac60da4130faadfc9b750'
DATASET_KEY = 'eventstoryline_olink_llm_embedding_onto_owltime'
SHOT_TYPE = 'all'
TOTAL_DOCS = 443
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
        'X-Title':'RAGTree KBS 3-shot EventStoryLine test'})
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



def evaluated_triples(relations, allowed_labels, original):
    """Reproduce the saved KBS evaluator's relation-label population.

    Saved source documents may carry relations not in the evaluated schema.
    Do not count such out-of-schema gold relations as false negatives.
    """
    return {triple for triple in original.triple_set(relations) if triple[0] in allowed_labels}


def load_archived_eventstoryline(run, original):
    """Validate the completed EventStoryLine run, never the FinCausal run."""
    if not run.is_dir():
        raise RuntimeError('Missing archived EventStoryLine experiment: ' + str(run))
    manifest=read_json(run/'manifest.json')
    if manifest.get('run_id')!=SOURCE_RUN or manifest.get('protocol_mode')!='controlled_revision_v2':
        raise RuntimeError('Unexpected EventStoryLine run identity or protocol')
    args=manifest.get('job',{}).get('arguments',[])
    for flag,value in (('--dataset-key',DATASET_KEY),('--growlrag-shot-num','3'),('--growlrag-shot-type',SHOT_TYPE)):
        if flag not in args or args[args.index(flag)+1]!=value:
            raise RuntimeError(f'Original notebook recipe mismatch: expected {flag} {value}')
    records={}
    for file in sorted((run/'records').glob('*.json')):
        row=read_json(file)
        if row.get('status')!='done' or row.get('run_id')!=SOURCE_RUN:continue
        did=row.get('document_id')
        if not isinstance(did,str) or not isinstance(row.get('source_document'),dict):
            raise RuntimeError(f'Invalid archived record: {file}')
        if did in records:raise RuntimeError('Duplicate archived ID: '+did)
        records[did]=row
    if len(records)!=TOTAL_DOCS:
        raise RuntimeError(f'Expected {TOTAL_DOCS} completed records, found {len(records)}')
    # Use the EXACT relation schema and counts of the archived KBS evaluator.
    # This is essential on EventStoryLine: archived sources contain 55 gold
    # annotations outside the two relation labels evaluated by the KBS report.
    metrics_path=run/'metrics.json'
    if not metrics_path.is_file():
        raise RuntimeError(f'Archived evaluation report missing: {metrics_path}')
    metrics=read_json(metrics_path)
    eval_metrics=metrics.get('metrics') or {}
    per_relation=eval_metrics.get('per_relation') or {}
    evaluated_labels=frozenset(per_relation)
    if evaluated_labels != frozenset(('FALLING_ACTION','PRECONDITION')):
        raise RuntimeError(f'Unexpected EventStoryLine evaluation relation labels: {sorted(evaluated_labels)}')
    reported=eval_metrics.get('counts') or {}
    expected=(reported.get('tp'),reported.get('fp'),reported.get('fn'))
    if metrics.get('status')!='complete' or expected!=(106,504,9534):
        raise RuntimeError(f'Unexpected saved KBS evaluation report: status={metrics.get("status")}, counts={expected}')
    totals=original.aggregate((evaluated_triples(r['source_document'].get('relations'),evaluated_labels,original),
              evaluated_triples(r.get('pred_relations'),evaluated_labels,original)) for r in records.values())
    if (totals['tp'],totals['fp'],totals['fn'])!=expected:
        raise RuntimeError(f'Archived EventStoryLine counts differ from saved report AFTER schema alignment: {totals}, expected {expected}. Do not execute.')
    return records,totals,evaluated_labels


def eventstoryline_examples(run, repo, cls, archive, allowed_labels):
    """Build three original-format demonstrations and exclude their IDs from scoring.

    `all` means every type is eligible, not the literal doc type "all".
    EventStoryLine has no disjoint train subset in the evaluated 443 docs.
    Three examples must therefore be held out of this diagnostic evaluation.
    """
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError('PyYAML is required') from exc
    overlay=run/'overlay_shard_0.yaml'
    if not overlay.is_file():
        raise RuntimeError(f'No original dataset overlay at {overlay}')
    cfg=yaml.safe_load(overlay.read_text(encoding='utf-8')) or {}
    path_value=((cfg.get('datasets') or {}).get('preprocessed') or {}).get(DATASET_KEY)
    if not path_value:
        raise RuntimeError(f'{DATASET_KEY} missing from {overlay}')
    path=Path(path_value)
    if not path.is_absolute():path=repo/path
    if not path.is_file():
        raise RuntimeError(f'Missing original EventStoryLine JSONL: {path}')

    # Match the original JSONL order while retaining canonical archived run IDs.
    # The original collecter's `doc.get("type") == "all"` is a bug: `all` must
    # disable type filtering, as it already does in the prediction runner.
    raw_by_archived_id={}
    reverse={}
    for did, record in archive.items():
        src=record['source_document']
        for key in ('document_id','id'):
            value=src.get(key)
            if isinstance(value,str) and value:
                reverse.setdefault(value,[]).append(did)
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():continue
            doc=json.loads(line)
            if not isinstance(doc,dict):continue
            candidate_ids=[]
            for key in ('document_id','id'):
                value=doc.get(key)
                if isinstance(value,str) and value:
                    if value in archive:candidate_ids.append(value)
                    candidate_ids.extend(reverse.get(value,[]))
            for did in candidate_ids:
                if did not in raw_by_archived_id:
                    raw_by_archived_id[did]=doc
                    break

    # If some archived documents have synthetic duplicate IDs, use their saved
    # source document as a fallback. This is explicit in the experiment report.
    usable=[]
    for did, record in archive.items():
        doc=raw_by_archived_id.get(did,record['source_document'])
        rels=doc.get('relations') or {}
        if not isinstance(rels,dict):continue
        if not any(isinstance(rels.get(label),list) and len(rels[label])>0
                   for label in allowed_labels):continue
        usable.append((did,doc,did in raw_by_archived_id))
    # Match original dataset order for all candidates found in JSONL.
    raw_order={id(doc):i for i, doc in enumerate(raw_by_archived_id.values())}
    usable.sort(key=lambda x: (0,raw_order[id(x[1])],x[0]) if x[2]
                else (1,0,x[0]))
    if len(usable)<3:
        raise RuntimeError(f'Only {len(usable)} eligible labeled EventStoryLine examples; need three')
    chosen=usable[:3]
    heldout_ids=tuple(row[0] for row in chosen)
    if len(set(heldout_ids))!=3:
        raise RuntimeError('Non-unique held-out IDs; refusing overlap')
    shots=[row[1] for row in chosen]
    formatter=cls.__new__(cls)
    formatter.max_fewshot_sentences=3
    formatter.max_fewshot_entities=12
    formatter.max_fewshot_pairs_per_rel=6
    rendered=formatter._format_few_shots_block(shots,sorted(allowed_labels))
    headings=[int(i) for i in re.findall(r'(?m)^### Example ([1-9][0-9]*)\s*$',rendered)]
    if headings!=[1,2,3]:
        raise RuntimeError(f'Original GrOWL-RAG formatter failed to produce three examples: {headings}')
    print('HELD-OUT DEMONSTRATION IDS (never scored):',*heldout_ids,sep='\n  ')
    print('EXAMPLE PROVENANCE:',sum(row[2] for row in chosen),
          'from original JSONL,',sum(not row[2] for row in chosen),'from saved source records')
    return (formatter,shots),heldout_ids,{'jsonl':str(path.relative_to(repo)) if path.is_relative_to(repo) else str(path),
        'source_counts':{'original_jsonl':sum(row[2] for row in chosen),
                         'saved_source_fallback':sum(not row[2] for row in chosen)},
        'heldout_ids':list(heldout_ids),
        'example_fingerprints':[sha({'text':x.get('text'),'title':x.get('title'),
            'sentences':x.get('sentences'),'entities':x.get('entities'),
            'relations':x.get('relations')}) for x in shots]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=Path('.'))
    ap.add_argument('--sample', default='100', help='100, 440, or all (440 scored + 3 held-out examples)')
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
    requested_all=args.sample=='all'
    if requested_all:args.sample=str(TOTAL_DOCS-3)
    try:n=int(args.sample)
    except ValueError:ap.error('--sample must be 1..443 or all')
    if not 1<=n<=TOTAL_DOCS-3 or not 1<=args.workers<=32 or not 1<=args.batch<=TOTAL_DOCS:
        ap.error('sample 1..440 (3 held out from 443), workers 1..32, batch 1..443')
    if args.retries<0 or args.retries>8 or args.timeout<20 or args.backoff<0 or args.cooldown<0:
        ap.error('invalid retries/timeout/backoff/cooldown')

    repo=args.repo.resolve()
    sys.path.insert(0,str(repo))
    try:
        # Existing FinCausal helper is imported for GENERIC prompt/parse/scoring
        # functions only. All runs and dataset sources below are EventStoryLine.
        import kbs_vllm_growlrag_fincausal_200 as original
    except ImportError as exc:
        raise RuntimeError('Missing kbs_vllm_growlrag_fincausal_200.py at repo root (helper functions only; no FinCausal requests)') from exc
    from ragtree.processing.rag.strategies.growlrag_relations import GrowlRagRelationStrategy
    run=repo/'results/kbs_journal/openrouter/main_gpt/growlrag/eventstoryline'/SOURCE_RUN
    archive,full,evaluated_labels=load_archived_eventstoryline(run, original)
    original_examples,heldout_ids,shot_provenance=eventstoryline_examples(
        run,repo,GrowlRagRelationStrategy,archive,evaluated_labels)
    available=set(archive)-set(heldout_ids)
    if len(available)!=TOTAL_DOCS-3:
        raise RuntimeError('Held-out population is not exactly 440 documents')
    if requested_all:n=len(available)
    if n>len(available):
        raise RuntimeError(f'Only {len(available)} evaluation documents remain after holding out 3 demos. '
                           'Use --sample all to evaluate all 440 without leakage.')
    ids=sorted(available)
    random.Random(SEED).shuffle(ids)
    selected=ids[:n]
    assert not set(selected).intersection(heldout_ids), 'Gold-example leakage detected'

    prompts={}; original_headings=Counter(); mismatches=[]
    local_dir=repo/'results/kbs_provider_ab/local_vllm_growlrag_eventstoryline_seed42_notebook_3shots'
    local_matches=0; has_local=0
    for did in selected:
        old_messages,old_params,source=original.get_archived_prompt(run,did)
        headings=original.examples_in(old_messages)
        original_headings[str(headings)]+=1
        labels=list(archive[did]['pred_relations'])
        messages,reconstructed=original.with_three_examples(old_messages, labels, original_examples)
        if original.examples_in(messages)!=[1,2,3]:
            raise RuntimeError('Did not verify 3 actual examples for '+did)
        api_body=generation_payload(messages,args.generation,args.routing)
        base_body=strip_route(api_body)
        # Fingerprint with local request BEFORE provider routing when a matching
        # local EventStoryLine record happens to exist (optional).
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
    out=repo/'results/kbs_provider_ab'/f'openrouter_3shot_growlrag_eventstoryline_seed42_{args.generation}_{args.routing}_heldout3'
    out.mkdir(parents=True,exist_ok=True)
    config={'seed':SEED,'run':SOURCE_RUN,'model':MODEL,'routing':args.routing,
            'generation':args.generation,'examples':3,'example_source':'EventStoryLine all-type, held out from evaluation',
            'heldout_ids':list(heldout_ids),'example_provenance':shot_provenance,
            'source':'archived target, ontology context and system prompt; original-format disjoint heldout examples',
            'provider_api':'OpenRouter direct','n_docs_max':TOTAL_DOCS}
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

    print(f'ARCHIVED DEEPINFRA: {len(archive)} docs, full micro-F1={full["f1"]*100:.2f}%')
    print(f'DIAGNOSTIC SCORING: 3 held-out demonstrations, {len(available)} eligible evaluation docs; no overlap')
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
    core_dir=repo/'results/kbs_provider_ab/coreweave_growlrag_eventstoryline_seed42'
    for did in selected:
        if did not in saved:continue
        gold=evaluated_triples(archive[did]['source_document'].get('relations'),evaluated_labels,original)
        deep=evaluated_triples(archive[did].get('pred_relations'),evaluated_labels,original)
        new=evaluated_triples(saved[did]['prediction_relations'],evaluated_labels,original)
        deep_pairs.append((gold,deep));new_pairs.append((gold,new))
        rescue_count+=int(saved[did].get('rescue_applied',False))
        parse_count+=int(saved[did].get('parse_failed',False))
        local_file=local_dir/(digest(did)+'.json')
        if local_file.is_file():
            l=read_json(local_file)
            local_pairs.append((gold,evaluated_triples(l['pred_relations'],evaluated_labels,original)))
            if l.get('recovery_applied'):local_overrides+=1
            else:local_exact+=1
        core_file=core_dir/(digest(did)+'.json')
        if core_file.is_file():
            core=read_json(core_file)
            core_pairs.append((gold,evaluated_triples(core['pred_relations'],evaluated_labels,original)))
    report={'dataset':'eventstoryline','method':'growlrag','model':MODEL,
            'routing':args.routing,'generation':args.generation,
            'requested':n,'completed':len(saved),'missing':len(selected)-len(saved),
            'dataset_total':TOTAL_DOCS,'eligible_evaluation_docs':len(available),
            'heldout_demonstration_ids':list(heldout_ids),
            'example_provenance':shot_provenance,
            'three_examples_verified':True,'archived_example_counts':dict(original_headings),
            'evaluated_relation_labels':sorted(evaluated_labels),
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
            'caveat':'Held-out demonstration setting: three of the 443 source documents are used as examples '
                     'and excluded from both old/new F1, leaving 440 evaluation docs. '
                     'Therefore do not directly compare this number to the original full-443 F1. '
                     'Three-shot reconstructed prompts differ from archived two-shot OpenRouter prompts. '
                     'Local vLLM comparison is shown only if a corresponding EventStoryLine run is saved. '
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
