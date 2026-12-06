#!/usr/bin/env python3
"""Local vLLM GrOWL-RAG / FinCausal controlled test, same 200 IDs as CoreWeave.

Default is read-only. On --execute sends requests ONLY to an explicitly specified
local vLLM OpenAI-compatible endpoint (127.0.0.1), never to OpenRouter.
Enforces THREE actual GrOWL-RAG examples in every outgoing prompt. The saved
DeepInfra request sometimes has only two, even though the manifest requests 3.
When fewer than three remain, replaces JUST the existing few-shot section with
three genuine training examples from the original RAGTree collector/formatter;
the system prompt, document and retrieved ontology context stay untouched.

This separates 'same saved prompt' cases from 'rebuilt examples' cases.
No official checkpoints, runs, campaign configs or benchmarks are edited.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from urllib import request, error, parse

RUN_ID = '5514d2d9e0c017aebf340361'
MODEL = 'openai/gpt-oss-20b'
DATASET_KEY = 'fincausal_olink_llm_embedding_onto_fibocoreplus'
EXAMPLE_TYPE = 'train.csv'
SEED = 42


def sha_doc(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()[:24]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def hash_obj(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def triple_set(relations):
    found = set()
    if not isinstance(relations, dict):
        return found
    for label, pairs in relations.items():
        if not isinstance(pairs, list):
            continue
        for pair in pairs:
            if isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(v, str) for v in pair):
                found.add((label, pair[0], pair[1]))
    return found


def aggregate(entries):
    tp = fp = fn = 0
    for gold, predictions in entries:
        tp += len(gold & predictions)
        fp += len(predictions - gold)
        fn += len(gold - predictions)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def load_archived(run):
    if not run.is_dir():
        raise RuntimeError(f'Archived run does not exist: {run}')
    manifest = read_json(run / 'manifest.json')
    if manifest.get('run_id') != RUN_ID or manifest.get('protocol_mode') != 'controlled_revision_v2':
        raise RuntimeError('Run manifest does not match the frozen GrOWL-RAG/FinCausal experiment')
    arguments = manifest.get('job', {}).get('arguments', [])
    for flag, value in (('--growlrag-shot-num', '3'), ('--growlrag-shot-type', EXAMPLE_TYPE)):
        if flag not in arguments or arguments[arguments.index(flag) + 1] != value:
            raise RuntimeError(f'Archived experiment does not request expected {flag} {value}')
    records = {}
    for path in sorted((run / 'records').glob('*.json')):
        record = read_json(path)
        if record.get('status') != 'done' or record.get('run_id') != RUN_ID:
            continue
        doc_id = record.get('document_id')
        if not isinstance(doc_id, str) or not isinstance(record.get('source_document'), dict):
            raise RuntimeError(f'Invalid saved record: {path}')
        if doc_id in records:
            raise RuntimeError(f'Duplicate document ID: {doc_id}')
        records[doc_id] = record
    if len(records) != 967:
        raise RuntimeError(f'Expected 967 archived done documents, found {len(records)}')
    totals = aggregate((triple_set(r['source_document'].get('relations')),
                        triple_set(r.get('pred_relations'))) for r in records.values())
    if (totals['tp'], totals['fp'], totals['fn']) != (856, 72, 73):
        raise RuntimeError(f'Archived DeepInfra scores do not match saved official scores: {totals}')
    return records, totals


def get_archived_prompt(run, doc_id):
    calls = run / 'calls' / sha_doc(doc_id)
    accepted = []
    for path in sorted(calls.glob('*.json')):
        try:
            saved = read_json(path)
            req = saved.get('request') or {}
            if (saved.get('document_id') == doc_id and not saved.get('error') and
                    saved.get('response') and isinstance(req.get('messages'), list)):
                accepted.append((saved.get('timestamp', 0), path, req))
        except (ValueError, OSError, TypeError):
            continue
    if not accepted:
        raise RuntimeError(f'No successful saved request (and retrieved context) for {doc_id}: {calls}')
    _, path, req = max(accepted, key=lambda row: row[0])
    if req.get('model') not in ('openrouter/openai/gpt-oss-20b', 'openai/gpt-oss-20b'):
        raise RuntimeError(f'Unexpected source model: {req.get("model")}')
    messages = req['messages']
    if len(messages) != 2 or [m.get('role') for m in messages] != ['system', 'user']:
        raise RuntimeError('Unexpected system/user message structure: ' + doc_id)
    if not all(isinstance(m.get('content'), str) for m in messages):
        raise RuntimeError('Missing prompt text: ' + doc_id)
    return messages, req.get('parameters') or {}, path


def examples_in(messages):
    user_text = messages[1]['content']
    block = user_text.split('## Few-shot examples (optional guidance)', 1)
    if len(block) != 2:
        return []
    # Ignore the target document's final output-format example.
    block = block[1].split('## Document', 1)[0]
    headings = re.findall(r'(?m)^### Example ([1-9][0-9]*)\s*$', block)
    return [int(x) for x in headings]


def original_examples(run, repo, parser_cls):
    """Call the *existing* RAGTree example collector and formatter exactly."""
    from scripts.run_growlrag_relations import _collect_few_shots
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError('PyYAML is required to resolve the original dataset path') from exc
    overlay = run / 'overlay_shard_0.yaml'
    if not overlay.is_file():
        raise RuntimeError(f'Cannot rebuild examples without original overlay YAML: {overlay}')
    cfg = yaml.safe_load(overlay.read_text(encoding='utf-8'))
    ds = (cfg.get('datasets') or {}).get('preprocessed') or {}
    filename = ds.get(DATASET_KEY)
    if not filename:
        raise RuntimeError(f'Dataset {DATASET_KEY} not present in saved overlay')
    path = Path(filename)
    if not path.is_absolute():
        path = repo / path
    if not path.is_file():
        raise RuntimeError(f'Original training-example dataset unavailable: {path}')
    shots = _collect_few_shots(path, shot_type=EXAMPLE_TYPE, shot_num=3, shot_skip=0, shot_limit=None)
    if len(shots) != 3:
        raise RuntimeError(f'Original example collector produced {len(shots)} instead of THREE')
    formatter = parser_cls.__new__(parser_cls)
    formatter.max_fewshot_sentences = 3
    formatter.max_fewshot_entities = 12
    formatter.max_fewshot_pairs_per_rel = 6
    return formatter, shots


def with_three_examples(messages, labels, example_source):
    """Keep exact 3-shot prompts; repair 0/1/2-shot sections from train.csv.

    Do not append another example to the existing text: the original formatting
    and train selection must be reused, and leaving existing 2-shot text behind
    would silently result in five demonstrations or duplicate headings.
    """
    heads = examples_in(messages)
    if heads == [1, 2, 3]:
        return messages, False
    if heads not in ([], [1], [1, 2]):
        raise RuntimeError(f'Unexpected example headings {heads}; cannot safely replace')
    if example_source is None:
        raise RuntimeError('Original train.csv example collector is required')

    formatter, shots = example_source
    block = formatter._format_few_shots_block(shots, labels)
    rendered_heads = [int(x) for x in re.findall(
        r'(?m)^### Example ([1-9][0-9]*)\s*$', block)]
    if rendered_heads != [1, 2, 3]:
        raise RuntimeError(f'Original formatter returned {rendered_heads}, not 3 examples')

    old = messages[1]['content']
    section_header = '## Few-shot examples (optional guidance)'
    document_marker = '## Document'
    if old.count(document_marker) != 1:
        raise RuntimeError('Could not locate unique target-document section')
    doc_index = old.index(document_marker)

    # Existing archived [1,2] must be removed, rather than duplicated.
    if section_header in old:
        if old.count(section_header) != 1:
            raise RuntimeError('Multiple example sections in archived prompt')
        section_index = old.index(section_header)
        if section_index >= doc_index:
            raise RuntimeError('Few-shot section is not before document section')
        prefix = old[:section_index]
    else:
        if heads:
            raise RuntimeError('Example headings found outside the expected section')
        prefix = old[:doc_index]
    tail = old[doc_index:]
    insertion = ('## Few-shot examples (optional guidance)\n'
                 'Follow the pattern: output JSON with allowed relation types and ID pairs.\n'
                 + block + '\n\n')
    repaired = [{'role': 'system', 'content': messages[0]['content']},
                {'role': 'user', 'content': prefix.rstrip() + '\n\n' + insertion + tail}]
    if examples_in(repaired) != [1, 2, 3]:
        raise RuntimeError('Rebuilt prompt failed exactly-three-example validation')
    # Important: prompt target and retrieved ontology context, including the
    # document section and anything after it, must be byte-for-byte preserved.
    if not repaired[1]['content'].endswith(tail):
        raise AssertionError('Target document / retrieval context changed')
    return repaired, True


def fetch_json(url, payload=None, *, timeout=180, retries=2):
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'}
    data = None if payload is None else canonical(payload).encode('utf-8')
    for attempt in range(retries + 1):
        try:
            req = request.Request(url, data=data, headers=headers,
                                  method='GET' if payload is None else 'POST')
            # Never route a localhost request through an HTTP(S) proxy.
            opener = request.build_opener(request.ProxyHandler({}))
            with opener.open(req, timeout=timeout) as response:
                return json.load(response)
        except error.HTTPError as exc:
            message = exc.read(1000).decode('utf-8', 'replace')
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(10, 2 ** attempt)); continue
            raise RuntimeError(f'Local vLLM HTTP {exc.code}: {message}') from exc
        except (TimeoutError, OSError) as exc:
            if attempt < retries:
                time.sleep(min(10, 2 ** attempt)); continue
            raise RuntimeError(f'Local vLLM connection failure: {exc}') from exc


class EmptyFinalAnswer(RuntimeError):
    pass


def response_diagnostic(reply):
    choice = (reply.get('choices') or [{}])[0]
    message = choice.get('message') or {}
    usage = reply.get('usage') or {}
    reasoning = message.get('reasoning') or message.get('reasoning_content') or ''
    details = usage.get('completion_tokens_details') or {}
    return {
        'finish_reason': choice.get('finish_reason'),
        'completion_tokens': usage.get('completion_tokens'),
        'reasoning_tokens': details.get('reasoning_tokens'),
        'reasoning_chars': len(reasoning) if isinstance(reasoning, str) else None,
        'visible_chars': len(message.get('content') or '') if isinstance(message.get('content'), str) else 0,
    }


def content_of(reply):
    choices = reply.get('choices') or []
    if not choices:
        raise RuntimeError('No choices in local vLLM response')
    value = (choices[0].get('message') or {}).get('content')
    if isinstance(value, list):
        value = '\n'.join(part.get('text', '') for part in value if isinstance(part, dict))
    if not isinstance(value, str) or not value.strip():
        raise EmptyFinalAnswer('Local vLLM returned no final-answer text: '
                               + json.dumps(response_diagnostic(reply)))
    return value


def parse_with_original(parser, source_document, raw, labels):
    parsed = parser._extract_json_object(raw)
    if not isinstance(parsed, dict):
        return {label: [] for label in labels}, True
    mapped = parser._normalize_pred_endpoints_to_entity_ids(
        dict(source_document), parsed, labels, keep_debug=False)
    return parser._normalize_relation_dict(mapped, labels), False


def build_request(messages, archive_params, args):
    body = {'model': args.model, 'messages': messages, 'temperature': 0.0}
    if args.generation == 'matched':
        for k in ('temperature', 'top_p', 'max_tokens', 'max_completion_tokens', 'reasoning_effort'):
            if archive_params.get(k) is not None:
                body[k] = archive_params[k]
        if 'max_tokens' not in body and 'max_completion_tokens' not in body:
            raise RuntimeError('Saved request has no generation token cap')
    else:
        body['max_tokens'] = 1024  # original configs/default.yaml growlrag.backends.vllm
    return body


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=Path('.'))
    ap.add_argument('--sample', type=int, default=200, help='The same seed-42 sample as CoreWeave (1..967)')
    ap.add_argument('--workers', type=int, default=8, help='Local vLLM concurrency, default 8 (max 24)')
    ap.add_argument('--base-url', default='http://127.0.0.1:8000/v1',
                    help='Local vLLM /v1 root. This script refuses non-loopback URLs by default.')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--generation', choices=['notebook', 'matched'], default='notebook',
                    help='notebook: temp=0 max_tokens=1024; matched: saved OpenRouter parameters')
    ap.add_argument('--timeout', type=int, default=240)
    ap.add_argument('--retries', type=int, default=1)
    ap.add_argument('--check-server', action='store_true',
                    help='Check local /v1/models without inference, including in dry-run')
    ap.add_argument('--execute', action='store_true', help='Actually run local vLLM inference')
    ap.add_argument('--recover-final-empty', action='store_true',
                    help='ONLY when exactly one doc is pending, retry with low effort and 4096/8192 output tokens; explicitly annotate changed generation')
    args = ap.parse_args(argv)
    if not 1 <= args.sample <= 967 or not 1 <= args.workers <= 24 or not 10 <= args.timeout <= 600:
        ap.error('Sample 1..967; workers 1..24; timeout 10..600s')
    if args.retries not in range(4):
        ap.error('Retries must be 0..3')
    root_url = args.base_url.rstrip('/')
    parsed_url = parse.urlsplit(root_url)
    if (parsed_url.scheme != 'http' or parsed_url.hostname not in ('localhost', '127.0.0.1', '::1')
            or parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment):
        ap.error('Only a local http://127.0.0.1:<port>/v1 endpoint is allowed')
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from ragtree.processing.rag.strategies.growlrag_relations import GrowlRagRelationStrategy

    run = repo / 'results/kbs_journal/openrouter/main_gpt/growlrag/fincausal' / RUN_ID
    records, reference = load_archived(run)
    selection = sorted(records)
    random.Random(SEED).shuffle(selection)
    selection = selection[:args.sample]
    # Exact sample overlap with CoreWeave is verified by its saved record IDs.
    cw_dir = repo / 'results/kbs_provider_ab/coreweave_growlrag_fincausal_seed42'
    existing_cw = {doc: read_json(cw_dir / (sha_doc(doc) + '.json'))
                   for doc in selection if (cw_dir / (sha_doc(doc) + '.json')).is_file()}
    if existing_cw and len(existing_cw) != args.sample:
        print(f'NOTE: CoreWeave comparison has only {len(existing_cw)}/{args.sample} documents; '
              'paired comparisons will use overlap only.')
    if len(existing_cw) == args.sample and any(x.get('document_id') != k for k, x in existing_cw.items()):
        raise RuntimeError('CoreWeave saved IDs do not match selected sample')

    # First preflight archived requests; load original collector only if needed.
    archived = {}
    missing_examples = []
    original_heading_counts = {}
    for doc_id in selection:
        messages, params, source = get_archived_prompt(run, doc_id)
        headings = examples_in(messages)
        original_heading_counts[len(headings)] = original_heading_counts.get(len(headings), 0) + 1
        if headings not in ([], [1], [1, 2], [1, 2, 3]):
            raise RuntimeError(f'Unexpected archived example structure for {doc_id}: {headings}')
        if headings != [1, 2, 3]:
            missing_examples.append(doc_id)
        archived[doc_id] = (messages, params, source)

    source = original_examples(run, repo, GrowlRagRelationStrategy) if missing_examples else None
    outgoing = {}
    for doc_id in selection:
        messages, params, saved_trace = archived[doc_id]
        labels = list(records[doc_id]['pred_relations'])
        if not labels:
            raise RuntimeError('No relation schema in archived prediction for ' + doc_id)
        rendered, reconstructed = with_three_examples(messages, labels, source)
        if examples_in(rendered) != [1, 2, 3]:
            raise RuntimeError('Three few-shot examples not present in request: ' + doc_id)
        payload = build_request(rendered, params, args)
        outgoing[doc_id] = {'payload': payload, 'sha': hash_obj(payload),
                            'prompt_modified': reconstructed,
                            'source_trace': str(saved_trace.relative_to(run))}

    label = 'notebook' if args.generation == 'notebook' else 'matched'
    output_dir = repo / 'results/kbs_provider_ab' / f'local_vllm_growlrag_fincausal_seed42_{label}_3shots'
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / 'experiment.json'
    meta = dict(model=args.model, base_url=root_url, generation=args.generation,
                sample_selection_seed=SEED, source_run_id=RUN_ID,
                examples=3, source_example_type=EXAMPLE_TYPE,
                note='Ontology retrieval is replayed from saved prompts, not re-executed')
    if meta_path.exists() and read_json(meta_path) != meta:
        raise RuntimeError('Existing experiment metadata mismatch; refusing mixed run')
    if not meta_path.exists():
        meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    for doc_id, values in outgoing.items():
        path = output_dir / (sha_doc(doc_id) + '.json')
        if path.exists():
            old = read_json(path)
            if old.get('document_id') != doc_id or old.get('request_sha256') != values['sha']:
                raise RuntimeError(f'Changed request fingerprint for existing prediction: {doc_id}')

    print(f'ARCHIVED: 967 documents, F1={reference["f1"]*100:.2f}%')
    print(f'LOCAL vLLM: sample={args.sample}, workers={args.workers}, generation={args.generation}')
    print(f'THREE EXAMPLES CONFIRMED for ALL {args.sample} outgoing prompts.')
    print(f'Archived examples per prompt (before correction): {dict(sorted(original_heading_counts.items()))}')
    print(f'Example sections reconstructed with ORIGINAL GrOWL-RAG code: {len(missing_examples)}')
    print(f'Prompts unchanged compared to DeepInfra: {args.sample-len(missing_examples)}')
    print(f'Output: {output_dir}')
    if not args.execute and not args.check_server:
        print('DRY RUN PASS. No local model calls. Add --check-server to verify connectivity.')
        return 0

    try:
        model_list = fetch_json(root_url + '/models', timeout=15, retries=0)
    except Exception as exc:
        raise RuntimeError(f'Cannot connect to local vLLM at {root_url}/models: {exc}. '
                           'Run curl -v --noproxy "*" --max-time 5 '
                           'http://127.0.0.1:8000/v1/models and ss -ltnp | grep :8000. '
                           'If vLLM is in Docker, 127.0.0.1 inside the container '
                           'is not necessarily the host loopback address.') from exc
    models = [row.get('id') for row in model_list.get('data', [])]
    if args.model not in models:
        raise RuntimeError(f'Local vLLM model mismatch: requested={args.model}, available={models}')
    print(f'LOCAL vLLM ONLINE: model {args.model} available.')
    if not args.execute:
        print('DRY RUN PASS. All three-shot prompts validated; no model calls.')
        return 0

    def one(doc_id):
        path = output_dir / (sha_doc(doc_id) + '.json')
        if path.exists():
            return read_json(path), True
        item = outgoing[doc_id]
        effective_payload = item['payload']
        recovery_applied = False
        recovery_attempts = []
        if args.recover_final_empty:
            # Controlled exception for the sole missing record. No inference is
            # issued with the known-to-fail 1024-token default on this retry.
            recovery_applied = True
            for max_tokens in (4096, 8192):
                effective_payload = dict(item['payload'], max_tokens=max_tokens,
                                         reasoning_effort='low')
                effective_payload.pop('max_completion_tokens', None)
                raw = fetch_json(root_url + '/chat/completions', effective_payload,
                                 timeout=args.timeout, retries=args.retries)
                diagnostic = response_diagnostic(raw)
                recovery_attempts.append(dict(max_tokens=max_tokens, **diagnostic))
                try:
                    content = content_of(raw)
                except EmptyFinalAnswer as exc:
                    print(f'RECOVERY: max_tokens={max_tokens} still returned no final answer: {exc}',
                          flush=True)
                    continue
                print(f'RECOVERY SUCCESS: max_tokens={max_tokens}, effort=low', flush=True)
                break
            else:
                raise EmptyFinalAnswer('No usable answer after 4096 and 8192 tokens; '
                                       f'diagnostics={json.dumps(recovery_attempts)}')
        else:
            raw = fetch_json(root_url + '/chat/completions', item['payload'],
                             timeout=args.timeout, retries=args.retries)
            content = content_of(raw)
        strategy = GrowlRagRelationStrategy.__new__(GrowlRagRelationStrategy)
        pred, malformed = parse_with_original(strategy, records[doc_id]['source_document'],
                                              content, list(records[doc_id]['pred_relations']))
        saved = dict(document_id=doc_id, model=args.model, generation=args.generation,
                     source_run_id=RUN_ID, request_sha256=item['sha'],
                     original_trace=item['source_trace'], prompt_modified=item['prompt_modified'],
                     fewshot_count=3, pred_relations=pred, parse_failed=malformed,
                     response_id=raw.get('id'), finish_reason=(raw.get('choices') or [{}])[0].get('finish_reason'),
                     usage=raw.get('usage') or {}, response_text=content, timestamp=time.time(),
                     recovery_applied=recovery_applied,
                     actual_request_sha256=hash_obj(effective_payload),
                     effective_max_tokens=effective_payload.get('max_tokens'),
                     effective_reasoning_effort=effective_payload.get('reasoning_effort'),
                     recovery_attempts=recovery_attempts)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + '\n')
        os.replace(temporary, path)
        return saved, False

    unfinished = [doc_id for doc_id in selection if not (output_dir / (sha_doc(doc_id) + '.json')).exists()]
    print(f'Already completed={args.sample-len(unfinished)}, pending={len(unfinished)}')
    errors = {}
    if args.recover_final_empty:
        if args.generation != 'notebook' or len(unfinished) != 1:
            raise RuntimeError('--recover-final-empty requires notebook mode with exactly ONE pending document. '
                               f'Currently pending={len(unfinished)}. Nothing was regenerated.')
        print('SINGLE-DOCUMENT RECOVERY: first try reasoning_effort=low, max_tokens=4096; '
              'then 8192 only on an empty final answer. Existing 199 records are untouched.')
    if unfinished:
        first = unfinished.pop(0)
        try:
            one(first)
            print('LOCAL SERVER PRECHECK PASSED (first prediction saved)')
        except Exception as exc:
            print('LOCAL SERVER PRECHECK FAILED:', str(exc)[:1000])
            return 2
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {executor.submit(one, doc_id): doc_id for doc_id in unfinished}
        for i, future in enumerate(as_completed(jobs), 1):
            doc_id = jobs[future]
            try:
                future.result()
            except Exception as exc:
                errors[doc_id] = str(exc)[:1000]
            if i % 20 == 0 or i == len(unfinished):
                print(f'Completed parallel tasks: {i}/{len(unfinished)}; errors={len(errors)}', flush=True)

    completed = {}
    for doc_id in selection:
        path = output_dir / (sha_doc(doc_id) + '.json')
        if path.exists():
            completed[doc_id] = read_json(path)

    d_pairs = []
    v_pairs = []
    cw_pairs = []
    same_prompt_pairs = []
    changed_docs = 0
    for doc_id in selection:
        if doc_id not in completed:
            continue
        row = completed[doc_id]
        gold = triple_set(records[doc_id]['source_document'].get('relations'))
        deep = triple_set(records[doc_id].get('pred_relations'))
        local = triple_set(row.get('pred_relations'))
        d_pairs.append((gold, deep))
        v_pairs.append((gold, local))
        if deep != local:
            changed_docs += 1
        if not row['prompt_modified'] and args.generation == 'matched':
            same_prompt_pairs.append((gold, local))
        if doc_id in existing_cw:
            cw_pairs.append((gold, triple_set(existing_cw[doc_id].get('pred_relations'))))
    recovery_docs = [d for d,r in completed.items() if r.get('recovery_applied')]
    result = dict(requested=args.sample, completed=len(completed), failed=errors,
                  source_run_id=RUN_ID, original_archived_967=reference,
                  paired_deepinfra=aggregate(d_pairs), paired_local_vllm=aggregate(v_pairs),
                  paired_coreweave=aggregate(cw_pairs), coreweave_available=len(cw_pairs),
                  different_predictions=changed_docs,
                  three_examples_per_prompt=True,
                  prompts_rebuilt=len(missing_examples), archived_example_counts=original_heading_counts,
                  generation=args.generation, recovery_override_count=len(recovery_docs),
                  recovery_override_document_ids=recovery_docs,
                  recovery_note=('WARNING: a small subset used low-effort extended-token rescue, '
                                 'not strictly homogeneous 1024-token notebook decoding.'
                                 if recovery_docs else None),
                  strict_provider_only_comparison=(args.generation == 'matched' and not missing_examples),
                  caveat='Provider-only comparison is valid only when prompts and generation parameters are unchanged; '
                         'notebook mode changes token cap relative to archived OpenRouter requests. '
                         'Rebuilt examples also change request text.')
    result_path = output_dir / 'comparison.json'
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(f'\nPAIRED {len(completed)}/{args.sample}: '
          f'DeepInfra F1={result["paired_deepinfra"]["f1"]*100:.2f}% | '
          f'local vLLM F1={result["paired_local_vllm"]["f1"]*100:.2f}%')
    if cw_pairs:
        print(f'CoreWeave F1={result["paired_coreweave"]["f1"]*100:.2f}% '
              f'on its {len(cw_pairs)} saved documents')
    print('Comparison saved:', result_path)
    if recovery_docs:
        print(f'WARNING: {len(recovery_docs)} recovered document(s) used expanded output limits; '
              'results are not strictly identical decoding settings across all documents.')
    if missing_examples:
        print('IMPORTANT: examples were reconstructed: this is a THREE-SHOT prompt test, '
              'not a byte-identical provider-only replay.')
    if errors:
        print(f'Incomplete: {len(errors)} requests; rerun same command to resume.')
        return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
