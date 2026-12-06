#!/usr/bin/env python3
"""Repair ONLY truncated EventStoryLine GrOWL-RAG JSON responses (separate results).

Zero inference by default. Uses existing 440-document 3-shot prompts, original
RAGTree parser, and same held-out demo IDs; does not touch production or 440
existing prediction files. Independent of the main comparison.json (which was
accidentally overwritten by an earlier wrongly packaged script).
Successful fixes are stored in /targeted_length_repair/.

  python kbs_eventstoryline_targeted_repair.py
  source ~/.config/ragtree/openrouter.env
  python kbs_eventstoryline_targeted_repair.py --workers 3 --execute
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

BASE='openrouter_3shot_growlrag_eventstoryline_seed42_notebook_preferred_heldout3'
SOURCE_RUN='465ac60da4130faadfc9b750'

def by_label(gold, pred):
    labels=set(t[0] for t in gold)|set(t[0] for t in pred)
    return {x:(len({t for t in gold if t[0]==x}&{t for t in pred if t[0]==x}),
               len({t for t in pred if t[0]==x}-{t for t in gold if t[0]==x}),
               len({t for t in gold if t[0]==x}-{t for t in pred if t[0]==x})) for x in labels}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--timeout',type=int,default=220)
    p.add_argument('--retries',type=int,default=3)
    p.add_argument('--backoff',type=float,default=3.0)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if not 1<=args.workers<=12 or args.retries<0 or args.retries>6 or args.timeout<10:
        p.error('workers=1..12, retries=0..6, timeout>=10')
    repo=args.repo.resolve()
    sys.path.insert(0,str(repo))
    import kbs_openrouter_3shot_growlrag_eventstoryline as exp
    import kbs_vllm_growlrag_fincausal_200 as orig
    from ragtree.processing.rag.strategies.growlrag_relations import GrowlRagRelationStrategy as Strategy
    if exp.SOURCE_RUN!=SOURCE_RUN:
        raise RuntimeError('Installed script uses a different archival run; refusing')
    root=repo/'results/kbs_provider_ab'/BASE
    old_run=repo/'results/kbs_journal/openrouter/main_gpt/growlrag/eventstoryline'/SOURCE_RUN
    # The previous incorrectly packaged "repair" file overwrote comparison.json
    # with a 100-document summary. It DID NOT overwrite the individual 440
    # saved predictions. Validate experiment.json instead of relying on that
    # mutable, now-obsolete aggregate report.
    experiment_path = root/'experiment.json'
    if not experiment_path.is_file():
        raise RuntimeError('Missing original immutable experiment metadata')
    experiment=exp.read_json(experiment_path)
    if (experiment.get('run')!=SOURCE_RUN or experiment.get('seed')!=42 or
            experiment.get('examples')!=3 or experiment.get('model')!='openai/gpt-oss-20b' or
            experiment.get('generation')!='notebook' or experiment.get('routing')!='preferred'):
        raise RuntimeError('Experiment identity mismatch. Refusing to mix runs.')
    current_summary=root/'comparison.json'
    if current_summary.is_file():
        current=exp.read_json(current_summary)
        if current.get('completed')!=440:
            print('NOTICE: comparison.json contains a',current.get('completed'),
                  'document summary; reconstructing the complete 440-doc evidence from saved files.')
    archive,full,labels=exp.load_archived_eventstoryline(old_run,orig)
    example_source,heldout,prov=exp.eventstoryline_examples(old_run,repo,Strategy,archive,labels)
    if list(heldout)!=experiment['heldout_ids']:
        raise RuntimeError('Held-out demo IDs differ from experiment identity; aborting')
    ids=sorted(set(archive)-set(heldout))
    if len(ids)!=440:raise RuntimeError('Invalid population')
    saved={}
    for doc_id in ids:
        f=root/(exp.digest(doc_id)+'.json')
        if not f.exists():raise RuntimeError('Missing original prediction '+str(f))
        data=exp.read_json(f)
        if data.get('document_id')!=doc_id or data.get('example_count')!=3:
            raise RuntimeError('Unexpected saved prediction record '+str(f))
        saved[doc_id]=data
    broken=[did for did in ids if saved[did].get('parse_failed')]
    bad_reasons=Counter(saved[d].get('finish_reason') for d in broken)
    print('EXISTING:',len(saved),'document predictions; truncated/parser failures:',len(broken),dict(bad_reasons))
    if not broken:
        print('No truncated parse failures remain to repair.')
    if len(broken)>30:
        raise RuntimeError('Unexpected number of malformed requests; inspect before spending')
    output=root/'targeted_length_repair'
    prepared={}
    for did in broken:
        old_messages,_,trace=orig.get_archived_prompt(old_run,did)
        messages,_=orig.with_three_examples(old_messages,list(archive[did]['pred_relations']),example_source)
        if orig.examples_in(messages)!=[1,2,3]:
            raise RuntimeError('Incorrect few-shot count on '+did)
        original_req=exp.generation_payload(messages,'notebook','preferred')
        expected=exp.sha(original_req)
        if saved[did].get('request_sha256')!=expected:
            raise RuntimeError('Prompt/route mismatch; will NOT re-run '+did)
        prepared[did]=(original_req,str(trace.relative_to(old_run)))
    # Detailed diagnostics for the FULL 440 doc population without API calls.
    def calc(overrides):
        pairs=[]; labelcounts=defaultdict(lambda:[0,0,0]); gold_by_doc={}
        mismatch=Counter(); gold_count=0; pred_count=0
        for did in ids:
            gold=exp.evaluated_triples(archive[did]['source_document'].get('relations'),labels,orig)
            predicted=(overrides.get(did) or saved[did]).get('prediction_relations') or {}
            pred=exp.evaluated_triples(predicted,labels,orig)
            pairs.append((gold,pred))
            for label,tup in by_label(gold,pred).items():
                for i in range(3):labelcounts[label][i]+=tup[i]
            gold_count+=len(gold);pred_count+=len(pred)
            if len(pred)==0 and len(gold)>0:mismatch['no_predictions_on_positive_doc']+=1
            gold_pairs={(a,b) for _,a,b in gold}
            gold_reverse={(b,a) for _,a,b in gold}
            mismatch['wrong_label_same_endpoints']+=sum((a,b) in gold_pairs for lab,a,b in (pred-gold))
            mismatch['reversed_endpoint_pairs']+=sum((a,b) in gold_reverse for lab,a,b in (pred-gold))
            gold_by_doc[did]=len(gold)
        return orig.aggregate(pairs),dict(labelcounts),dict(mismatch),gold_count,pred_count,gold_by_doc
    before,blabel,bdiag,gn,pn,goldcount=calc({})
    # Anchored to the *original* 440/440 report shared before the accidental
    # 100-doc overwrite. This guards against altered saved predictions.
    if (before['tp'],before['fp'],before['fn'])!=(339,2226,9257):
        raise RuntimeError(f'440-document predictions no longer match the original '
                           f'archive TP=339 FP=2226 FN=9257: {before}. No inference launched.')
    print('ORIGINAL:',f'F1={100*before["f1"]:.2f}%, TP={before["tp"]}, FP={before["fp"]}, FN={before["fn"]}')
    print('BY LABEL (TP, FP, FN):',dict(sorted(blabel.items())))
    print('ERROR PROXIES:',bdiag)
    print('Only these',len(broken),'records will be targeted (gold count each):')
    for did in broken:
        print(' -',did,'gold',goldcount[did],
              'saved max_tokens',saved[did].get('effective_max_tokens'),
              'finish',saved[did].get('finish_reason'))
    completed={}
    for did in broken:
        f=output/(exp.digest(did)+'.json')
        if f.exists():
            obj=exp.read_json(f)
            if obj.get('document_id')!=did or obj.get('original_request_sha256')!=saved[did]['request_sha256']:
                raise RuntimeError('Mismatched repair file '+str(f))
            if not obj.get('parse_failed'):
                completed[did]=obj
    todo=[did for did in broken if did not in completed]
    print('ALREADY REPAIRED:',len(completed),'PENDING:',len(todo))
    if not args.execute:
        print('DRY RUN: no API calls. Add --execute to retry only those documents.')
        print('The existing comparison.json is NOT modified by this script.')
        return 0
    import os
    key=os.environ.get('OPENROUTER_API_KEY')
    if not key:raise RuntimeError('Missing OPENROUTER_API_KEY')
    def do(did):
        first,trace=prepared[did]
        history=[]
        # 8192 first; only fall back to 16384 on continued truncation or parse failure.
        for limit in (8192,16384):
            req=exp.with_recovery(first,limit)
            response,errors=exp.request_one(req,key,args)
            choice=(response.get('choices') or [{}])[0]
            finish=choice.get('finish_reason')
            try:
                content=exp.final_text(response)
                parser=Strategy.__new__(Strategy)
                predictions,parse_failed=orig.parse_with_original(parser,archive[did]['source_document'],content,list(archive[did]['pred_relations']))
            except exp.EmptyFinal:
                content=''; predictions={};parse_failed=True
            history.append({'max_tokens':limit,'reasoning_effort':'low',
                            'finish_reason':finish,'parse_failed':parse_failed,
                            'errors':errors,'usage':response.get('usage') or {}})
            if not parse_failed:
                doc={'document_id':did,'original_request_sha256':saved[did]['request_sha256'],
                     'effective_request_sha256':exp.sha(req),'effective_max_tokens':limit,
                     'effective_reasoning_effort':'low','source_trace':trace,
                     'prediction_relations':predictions,'parse_failed':False,
                     'response_text':content,'finish_reason':finish,
                     'provider_response_name':response.get('provider'),
                     'usage':response.get('usage') or {},'attempts':history,
                     'generated_at':time.time()}
                exp.write_json_atomic(output/(exp.digest(did)+'.json'),doc)
                return did,limit,None
        return did,None,'Both 8192 and 16384 responses failed original JSON parsing'
    if todo:
        # Verify one request before scheduling parallel probes.
        first=todo.pop(0)
        try:
            r=do(first)
            print('PRECHECK:',r)
        except Exception as exc:
            print('PRECHECK FAILED:',str(exc)[:350]);return 2
        failed={}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(do,did):did for did in todo}
            for future in as_completed(futures):
                did=futures[future]
                try:print('RESULT:',future.result())
                except Exception as exc:failed[did]=str(exc)
    else:failed={}
    overrides={}
    for did in broken:
        f=output/(exp.digest(did)+'.json')
        if f.exists():
            doc=exp.read_json(f)
            if not doc.get('parse_failed') and doc.get('document_id')==did:
                overrides[did]=doc
    new,nlabel,ndiag,_,_,_=calc(overrides)
    report={'dataset':'eventstoryline','method':'growlrag',
            'population':'same original 440 eval documents, same 3 held-out demonstrations',
            'archived_output_folder':str(root),'repairs_folder':str(output),
            'original':before,'repaired':new,'repaired_documents':len(overrides),
            'unrepaired_documents':[did for did in broken if did not in overrides],
            'original_per_label':blabel,'repaired_per_label':nlabel,
            'original_error_proxies':bdiag,'repaired_error_proxies':ndiag,
            'errors':failed,'note':'Diagnostics/repair. No original checkpoint or prediction files overwritten. '
                   'Changed output budgets on repaired documents only; cannot be treated as uniform decoding.'}
    # Preserve a reconstructed full-population baseline separately even
    # though a previous wrong script overwrote the 440-doc comparison.json.
    baseline={'dataset':'eventstoryline','method':'growlrag',
              'completed':440,'requested':440,'missing':0,
              'heldout_demonstration_ids':list(heldout),
              'original_full440_score':before,
              'previous_two_shot_score_on_same440':orig.aggregate(
                  (exp.evaluated_triples(archive[did]['source_document'].get('relations'),labels,orig),
                   exp.evaluated_triples(archive[did].get('pred_relations'),labels,orig))
                  for did in ids),
              'parse_failures_before_repair':len(broken),
              'recovery_overrides_before_repair':sum(bool(v.get('rescue_applied')) for v in saved.values()),
              'note':'Recovered from 440 independent saved prediction files. Does not replace comparison.json.'}
    exp.write_json_atomic(output/'full440_restored_from_records.json',baseline)
    exp.write_json_atomic(output/'comparison_repaired.json',report)
    print('\nRE-SCORED: original F1={:.2f}%, repaired F1={:.2f}%; {} / {} truncated outputs rescued'.format(
        before['f1']*100,new['f1']*100,len(overrides),len(broken)))
    print('Saved:',output/'comparison_repaired.json')
    return 0 if len(overrides)==len(broken) else 3

if __name__=='__main__':raise SystemExit(main())
