#!/usr/bin/env python3
"""Faithful ORIGINAL RAGTree GrOWL-RAG/MAVEN-ERE runner with only the model transport changed.

Reuses the archived original runner functions and installed original RAGTree components:
  scripts/run_growlrag_relations.py.prepare_growlrag_context
  archived ragtree.processing.orchestrators.relations_runner._determine_relation_types_for_doc
  ragtree.processing.rag.strategies.growlrag_relations.GrowlRagRelationStrategy.predict_relations
  ragtree.evaluation.relations.runner.evaluate_relations

The original notebook uses --doc-type-filter all and --growlrag-shot-type train.csv,
REQUESTING three demonstrations but COLLECTING ZERO due to its literal type
matching. Preserve the original zero-shot behavior over all 3,516 records.
The original per-document relation schema is taken from gold annotation keys
(label-set leakage). The original historical reference is 6.08% micro-F1.
Loads the SHA-verified original runner from a separate file without replacing the
KBS-modified relations_runner.py installed on your server.
No changes to source, default.yaml, production SQLite, or production results.

Dry run (no paid requests):
    python kbs_original_notebook_growlrag_maven_ere_openrouter.py --sample 50
Paid test (12 parallel workers, resumable):
    source ~/.config/ragtree/openrouter.env
    python kbs_original_notebook_growlrag_maven_ere_openrouter.py --sample 50 --workers 12 --execute
Extend only after review:
    python kbs_original_notebook_growlrag_maven_ere_openrouter.py --sample all --workers 12 --execute
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from urllib import request, error

MODEL='openai/gpt-oss-20b'
DATASET='maven_ere_olink_llm_embedding_onto_EventKG'
API='https://openrouter.ai/api/v1/chat/completions'
OUTPUT='results/kbs_provider_ab/original_notebook_maven_ere_openrouter'
REFERENCE_SHA={
  'launcher':'5984e866ef56c2b725efd704e6a7cfc772c5bdd7ee1e9af9c5d533ce5df6476d',
  'strategy':'932c70ecc2035a653169e4e892dd9760516c0a6e45de00a30f645927402e40fc',
  'runner':'c016ebb7b4341beceb855c3581b21c7bed6377811f10cf19f037b93c38bea1f1',
  'config':'0adbcde5ee96d1db65ce18128d74322a541a6f8e4115e49bc5dc83c35a7e5144',
}


def canonical(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'))


def h(v):
    if isinstance(v,bytes): raw=v
    else:raw=canonical(v).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def atomic_json(path:Path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def read_json(path:Path):
    return json.loads(path.read_text(encoding='utf8'))


def source_modules(repo:Path, archived_runner:Path):
    # Import the ORIGINAL runner in an isolated module namespace: neither
    # replace nor modify the currently installed KBS runner on the server.
    sys.path.insert(0,str(repo))
    spec_runner=importlib.util.spec_from_file_location(
        'kbs_archived_original_relations_runner',archived_runner)
    if not spec_runner or not spec_runner.loader:
        raise RuntimeError('Cannot load archived original runner: '+str(archived_runner))
    old_runner=importlib.util.module_from_spec(spec_runner)
    sys.modules[spec_runner.name]=old_runner  # dataclass module resolution
    spec_runner.loader.exec_module(old_runner)
    _resolve_paths_and_config=old_runner._resolve_paths_and_config
    _build_llm_config_from_yaml=old_runner._build_llm_config_from_yaml
    _determine_relation_types_for_doc=old_runner._determine_relation_types_for_doc
    RunnerLLMSections=old_runner.RunnerLLMSections
    from ragtree.processing.rag.strategies.growlrag_relations import GrowlRagRelationStrategy
    from ragtree.evaluation.relations.runner import evaluate_relations
    file=repo/'scripts/run_growlrag_relations.py'
    spec=importlib.util.spec_from_file_location('original_growlrag_launcher',file)
    if not spec or not spec.loader:raise RuntimeError('Cannot load the original RAGTree launcher '+str(file))
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    return (launcher,_resolve_paths_and_config,_build_llm_config_from_yaml,
            _determine_relation_types_for_doc,RunnerLLMSections,
            GrowlRagRelationStrategy,evaluate_relations)


class TemporaryUpstream(Exception):pass


class Router:
    """Original RAGTree .chat(messages) contract; OpenRouter transport only."""
    def __init__(self,key,route,timeout,retries,max_tokens,temperature,reasoning_effort,recover_empty=False):
        self.key,self.route,self.timeout,self.retries=key,route,timeout,retries
        self.max_tokens,self.temperature,self.reasoning_effort=max_tokens,temperature,reasoning_effort
        self.recover_empty=recover_empty
        self.last_response=None
        self.last_messages=None
        self.last_body=None
        self.last_recovery=None
        self.attempts=[]

    def _send(self,body):
        data=canonical(body).encode('utf-8')
        for attempt in range(self.retries+1):
            req=request.Request(API,data=data,headers={'Authorization':'Bearer '+self.key,
                'Content-Type':'application/json','X-Title':'Original RAGTree MAVEN-ERE Notebook Parity'},method='POST')
            try:
                with request.urlopen(req,timeout=self.timeout) as response:
                    return json.load(response)
            except error.HTTPError as exc:
                reason=exc.read(700).decode('utf-8',errors='replace')
                if exc.code in (408,429,500,502,503,504) and attempt<self.retries:
                    time.sleep(min(25,2**(attempt+1)));continue
                raise RuntimeError(f'OpenRouter HTTP {exc.code}: '+reason[:400]) from exc
            except (TimeoutError,OSError) as exc:
                if attempt<self.retries:
                    time.sleep(min(25,2**(attempt+1)));continue
                raise RuntimeError(f'Network error: {exc}') from exc
        raise AssertionError('Unreachable')

    @staticmethod
    def _answer(response):
        ch=(response.get('choices') or [{}])[0]
        txt=(ch.get('message') or {}).get('content')
        if isinstance(txt,list):
            txt='\n'.join(str(item.get('text','')) for item in txt if isinstance(item,dict))
        return txt if isinstance(txt,str) else ''

    def chat(self,messages):
        # Notebook VLLMClient calls .chat(messages) without generation kwargs.
        body={'model':MODEL,'messages':list(messages)}
        if self.max_tokens is not None:body['max_tokens']=self.max_tokens
        if self.temperature is not None:body['temperature']=self.temperature
        if self.reasoning_effort is not None:body['reasoning_effort']=self.reasoning_effort
        if self.route=='preferred':body['provider']={'order':['coreweave','deepinfra'],'allow_fallbacks':True}
        elif self.route in ('coreweave','deepinfra'):
            body['provider']={'only':[self.route],'allow_fallbacks':False}
        import re
        example_headings=re.findall(r'(?m)^### Example ([0-9]+)\s*$', messages[-1].get('content',''))
        if example_headings:
            raise RuntimeError(f'MAVEN-ERE original notebook is zero-shot; unexpected demonstrations: {example_headings}')
        self.last_messages=messages
        self.last_body=body
        self.last_recovery=None
        self.attempts=[]
        response=self._send(body)
        self.last_response=response
        ans=self._answer(response)
        self.attempts.append({'generation':'original', 'max_tokens':body.get('max_tokens'),
                              'finish_reason':(response.get('choices') or [{}])[0].get('finish_reason'),
                              'empty':not bool(ans.strip())})
        if self.recover_empty and not ans.strip():
            for cap in (4096,8192):
                retry=dict(body,max_tokens=cap,reasoning_effort='low')
                response=self._send(retry)
                ans=self._answer(response)
                self.last_response=response
                self.last_body=retry
                self.attempts.append({'generation':'recovery','max_tokens':cap,
                                      'finish_reason':(response.get('choices') or [{}])[0].get('finish_reason'),
                                      'empty':not bool(ans.strip())})
                if ans.strip():
                    self.last_recovery={'reason':'empty_final_answer','max_tokens':cap,
                                        'reasoning_effort':'low'}
                    break
        return ans


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--config',type=Path,default=None,help='Historical default.yaml if different from current server config')
    ap.add_argument('--sample',default='50',help='1..3516 or all; first N documents in original JSONL order')
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--batch',type=int,default=48)
    ap.add_argument('--routing',choices=['preferred','coreweave','deepinfra','auto'],default='preferred')
    ap.add_argument('--timeout',type=int,default=240)
    ap.add_argument('--retries',type=int,default=4)
    ap.add_argument('--max-tokens',type=int,default=None,help='Optional non-original override; creates separate experiment identity')
    ap.add_argument('--temperature',type=float,default=None,help='Optional non-original override')
    ap.add_argument('--reasoning-effort',choices=['low','medium','high'],default=None,help='Optional non-original override')
    ap.add_argument('--require-original-source',action='store_true',help='Refuse API calls if launcher, strategy, runner, or YAML differ from archived original')
    ap.add_argument('--recover-empty',action='store_true',help='Optional: retry empty final answers at 4096/8192 low reasoning; saved separately from exact notebook')
    ap.add_argument('--exclude-shot-docs',action='store_true',help='Not applicable to MAVEN-ERE: historical notebook has no demonstration documents')
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args()
    if a.exclude_shot_docs:
        ap.error('No MAVEN-ERE few-shot documents exist to exclude in the original notebook. Omit --exclude-shot-docs.')
    if not 1<=a.workers<=24 or not 1<=a.batch<=3516 or not 0<=a.retries<=8:
        ap.error('Workers 1..24, batch 1..3516, retries 0..8')
    repo=a.repo.resolve()
    if not (repo/'scripts/run_growlrag_relations.py').is_file():
        raise RuntimeError('Not a RAGTree repository: '+str(repo))
    os.chdir(repo)  # original Jupyter notebook runs from repository root
    archived_runner=repo/'kbs_archived_original_relations_runner.py'
    if not archived_runner.is_file():
        raise RuntimeError('Missing archived original runner beside parity script: '+str(archived_runner))
    archived_runner_hash=h(archived_runner.read_bytes())
    if archived_runner_hash!=REFERENCE_SHA['runner']:
        raise RuntimeError('Archived runner SHA-256 is wrong; refusing modified source: '+archived_runner_hash)
    launcher,resolve,build_llm,relation_types,sections_cls,strategy_cls,evaluate=source_modules(repo,archived_runner)
    cfg_path=a.config.resolve() if a.config else None
    path,unused_output,cfg=resolve(cfg_path,DATASET)
    docs=[]
    with path.open(encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            if not line.strip():continue
            doc=json.loads(line)
            # Preserve duplicate document_ids using original JSONL row identity.
            rowid=f'{len(docs):04d}-{h(doc)[:16]}'
            docs.append((rowid,doc))
    # Notebook uses --doc-type-filter all. Preserve EVERY original JSONL row,
    # including heterogeneous type labels; the original runner does not filter.
    if len(docs)!=3516:
        raise RuntimeError(f'Original MAVEN-ERE population expected 3516 documents; found {len(docs)}')
    if a.sample=='all':n=len(docs)
    else:
        try:n=int(a.sample)
        except ValueError:ap.error('sample 1..3516 or all')
    if not 1<=n<=len(docs):ap.error('sample 1..3516 or all')
    selected=docs[:n]
    sec=sections_cls(llm_section='growlrag',prompt_section='growlrag',system_prompt_key='growlrag_docre')
    llm=build_llm(cfg,sections=sec,backend_override='vllm',model_override=None)
    if llm.model!=MODEL:raise RuntimeError(f'Original notebook model differs from {MODEL}: {llm.model}')
    # Pass precisely the original notebook shot parameters, unchanged.
    prepared=launcher.prepare_growlrag_context(path,cfg,shot_type='train.csv',shot_num=3,shot_skip=0,shot_limit=None)
    shot_list=prepared.predict_kwargs['few_shots']
    if len(shot_list)!=0:
        raise RuntimeError(f'Original MAVEN-ERE notebook collected zero train.csv demonstrations, but this environment returned {len(shot_list)}; aborting BEFORE API calls')
    # DO NOT correct the collector or rewrite the ontology config.
    original_key=prepared.strategy_kwargs['ontology_key']
    ontology_location=str(prepared.strategy_kwargs['retriever'].ttl_path)
    ontology_file=Path(ontology_location)
    if not ontology_file.is_absolute():ontology_file=repo/ontology_file
    if not ontology_file.is_file():raise RuntimeError('Original ontology file is missing: '+str(ontology_file))
    shot_document_ids={str(d.get('document_id') or d.get('id')) for d in shot_list}
    shot_hashes={h(d) for d in shot_list}
    overlap=[rid for rid,d in selected if h(d) in shot_hashes or str(d.get('document_id') or d.get('id')) in shot_document_ids]
    print('ORIGINAL notebook launcher: scripts/run_growlrag_relations.py (unchanged)')
    print('Original input:',path)
    print('Original MAVEN-ERE documents:',len(docs),'selected for scoring:',len(selected))
    print('Demonstrations:',len(shot_list),'collected from train.csv; overlap:',len(overlap))
    print('EVALUATION POLICY: original all-doc protocol (selected subset if --sample N); zero demonstrations. GOLD-DERIVED document label schema.')
    print('Original GrOWL-RAG ontology key:',original_key,'TTL:',ontology_location)
    if original_key != 'docredontology':
        raise RuntimeError(f'Original MAVEN-ERE notebook shared config expected docredontology, got {original_key}; stop before API calls')
    print('Original system prompt length:',len(llm.system_prompt))
    print('Original requested demonstrations: 3; collector actually returned:',len(shot_list))
    print('Original client forwarded generation kwargs: NONE (unless explicitly overridden here)')
    n_linked=sum(d.get('ontology_links') is not None for _,d in selected)
    print('Documents with ontology_links field present:',n_linked,'/',len(selected))
    schema_counts=Counter(tuple(relation_types(d,None)) for _,d in selected)
    print('Input relation schemas (top 8):',schema_counts.most_common(8),'unique_schema_shapes=',len(schema_counts))
    # True original retrieval is performed by the original strategy when executed.
    # Notebook exact mode does not use previously saved rewritten prompts.
    src=repo/'ragtree/processing/rag/strategies/growlrag_relations.py'
    launcher_src=repo/'scripts/run_growlrag_relations.py'
    conf_file=cfg_path or (repo/'configs/default.yaml')
    current_sha={
        'launcher':h(launcher_src.read_bytes()),
        'strategy':h(src.read_bytes()),
        'runner':h((repo/'ragtree/processing/orchestrators/relations_runner.py').read_bytes()),
        'config':h(conf_file.read_bytes()),
    }
    # Only the currently *installed* runner may differ. Its original helper
    # functions are loaded from the independently SHA-verified archived file.
    differences=[key for key in REFERENCE_SHA
                 if key!='runner' and current_sha[key]!=REFERENCE_SHA[key]]
    print('Original runner source: ARCHIVED COPY VERIFIED (SHA-256 '+archived_runner_hash[:16]+')')
    if current_sha['runner']!=REFERENCE_SHA['runner']:
        print('Installed runner differs from historical archive; using isolated original helper functions.')
    print('Original archive source fingerprint parity:',
          'PASS (archived runner loaded)' if not differences
          else 'DIFFERENCES: '+', '.join(differences))
    if a.require_original_source and differences:
        raise RuntimeError('STOP BEFORE INFERENCE: non-runner source/config does not match archived RAGTree: '+', '.join(differences))
    identity={'dataset':DATASET,'doc_type_filter':'all','exclude_shot_docs':a.exclude_shot_docs,
              'demonstration_sha256':sorted(shot_hashes),'shot_eval_overlap_count':len(overlap),'source_sha256':h(path.read_bytes()),
              'notebook_launcher_sha256':h(launcher_src.read_bytes()),
              'strategy_sha256':h(src.read_bytes()),
              'config_sha256':h(conf_file.read_bytes()),
              'ontology_key':original_key,'ontology_sha256':h(ontology_file.read_bytes()),
              'backend_model':MODEL,'shot_type':'train.csv','shot_num_requested':3,
              'shot_num_effective':len(shot_list),'route':a.routing,'recover_empty':a.recover_empty,
              'max_tokens':a.max_tokens,'temperature':a.temperature,
              'reasoning_effort':a.reasoning_effort,
              'source':'original notebook algorithm; alternate transport only',
              'archived_source_fingerprint':current_sha,
              'original_runner_sha256':archived_runner_hash,
              'original_runner_load_mode':'isolated archived helper module',
              'installed_runner_differs':current_sha['runner']!=REFERENCE_SHA['runner'],
              'archived_source_differences':differences}
    # Output directory remains stable for a given configuration; different
    # generation settings will not mix because config fingerprint is checked.
    label='original' if all(v is None for v in (a.max_tokens,a.temperature,a.reasoning_effort)) else 'override'
    out=repo/OUTPUT/(a.routing+'_'+label+('_recover_empty' if a.recover_empty else ''))
    meta=out/'manifest.json'
    if meta.exists():
        if read_json(meta)!=identity:raise RuntimeError('Different inputs or code from saved experiment; choose distinct output directory')
    elif a.execute:
        out.mkdir(parents=True,exist_ok=True)
        atomic_json(meta,identity)
    current={}
    for rid,doc in selected:
        fp=out/'records'/(rid+'.json')
        if fp.exists():
            row=read_json(fp)
            if row.get('row_id')!=rid or row.get('source_sha256')!=h(doc):
                raise RuntimeError(f'Resume fingerprint mismatch: {fp}')
            current[rid]=row
    print('Existing records:',len(current),'pending:',n-len(current),'routing:',a.routing,'workers:',a.workers)
    print('Result directory:',out)
    if not a.execute:
        print('DRY RUN ONLY — no API calls, no checkpoint or results modification. Add --execute.')
        return
    token=os.environ.get('OPENROUTER_API_KEY')
    if not token:raise RuntimeError('OPENROUTER_API_KEY missing; source your env file')
    local=threading.local()

    class TransportOnlyGrowlRAG(strategy_cls):
        # The ONLY override: replace the model transport created by the base
        # class. The original constructor, retrieval, prompts and parser run.
        def _init_llm_client(self):
            return Router(token,a.routing,a.timeout,a.retries,a.max_tokens,
                          a.temperature,a.reasoning_effort,a.recover_empty)

    def task(item):
        rid,doc=item
        if not hasattr(local,'strategy'):
            # Initialize the ORIGINAL strategy as written, then swap only the
            # inference transport. Original predict_relations is unchanged.
            st=TransportOnlyGrowlRAG(llm,**prepared.strategy_kwargs)
            local.strategy=st
        st=local.strategy
        st.llm_client.last_response=None
        st.llm_client.last_body=None
        st.llm_client.last_messages=None
        st.llm_client.last_recovery=None
        st.llm_client.attempts=[]
        original_doc=copy.deepcopy(doc)
        rel_types=relation_types(original_doc,None)  # ORIGINAL per-document logic
        pred=st.predict_relations(original_doc,relation_types=rel_types,**prepared.predict_kwargs)
        response=st.llm_client.last_response or {}
        result={'row_id':rid,'source_sha256':h(doc),'document_id':doc.get('document_id') or doc.get('id'),
                'source_document':doc,'pred_relations':pred,
                'relation_types':rel_types,'request':st.llm_client.last_body,
                'response_provider':response.get('provider'),
                'response_model':response.get('model'),
                'finish_reason':(response.get('choices') or [{}])[0].get('finish_reason'),
                'usage':response.get('usage') or {},
                'response_text':((response.get('choices') or [{}])[0].get('message') or {}).get('content'),
                'recovery_override':st.llm_client.last_recovery,
                'inference_attempts':st.llm_client.attempts,
                'had_ontology_links':doc.get('ontology_links') is not None,
                'saved_at':time.time()}
        atomic_json(out/'records'/(rid+'.json'),result)
        return result

    pending=[(rid,doc) for rid,doc in selected if rid not in current]
    errors={}
    if pending:
        first=pending.pop(0)
        try:
            task(first)
            print('OpenRouter single-document precheck saved:',first[0])
        except Exception as exc:
            raise RuntimeError('PRECHECK FAILED before parallel requests: '+str(exc)[:600]) from exc
    while pending:
        wave=pending[:a.batch];pending=pending[a.batch:]
        successes=0;failed={}
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            future_map={pool.submit(task,row):row[0] for row in wave}
            for future in as_completed(future_map):
                rid=future_map[future]
                try:future.result();successes+=1
                except Exception as exc:failed[rid]=str(exc)[:500]
        errors.update(failed)
        print(f'WAVE saved {successes}/{len(wave)}; errors={len(failed)}; pending={len(pending)}',flush=True)
        if any('429' in v for v in failed.values()):time.sleep(20)
    # Assemble ONLY completed outputs; never count missing as completed.
    out.mkdir(parents=True,exist_ok=True)
    pred_file=out/'original_style_predictions.jsonl'
    done=0
    with pred_file.open('w',encoding='utf-8') as stream:
        for rid,doc in selected:
            p=out/'records'/(rid+'.json')
            if not p.exists():continue
            r=read_json(p)
            row=dict(doc);row['pred_relations']=r['pred_relations']
            stream.write(json.dumps(row,ensure_ascii=False)+'\n');done+=1
    metrics=evaluate(gold_path=path,pred_path=pred_file,doc_type_filter='all',ignore_labels=['null'])
    recovered=sum(bool(read_json(out/'records'/(rid+'.json')).get('recovery_override')) for rid,_ in selected if (out/'records'/(rid+'.json')).exists())
    empty_responses=sum(not bool((read_json(out/'records'/(rid+'.json')).get('response_text') or '').strip()) for rid,_ in selected if (out/'records'/(rid+'.json')).exists())
    truncated=sum(read_json(out/'records'/(rid+'.json')).get('finish_reason')=='length' for rid,_ in selected if (out/'records'/(rid+'.json')).exists())
    report={'recovery_overrides':recovered,'empty_answers':empty_responses,'truncated_answers':truncated,'selected':len(selected),'completed':done,'missing':len(selected)-done,'full_dataset':len(docs),
            'notebook_fidelity':(not a.recover_empty and all(x is None for x in (a.max_tokens,a.temperature,a.reasoning_effort))),'shot_eval_overlap_count':len(overlap),'inference_backend':'OpenRouter',
            'strategy':'unchanged original GrOWL-RAG',
            'note':'Historical notebook reference: MAVEN-ERE all 3516 docs, 6.08% F1 (1815 TP, 11873 FP, 44199 FN). The original train.csv collector returned ZERO demonstrations; relation labels come from gold-derived per-document schema. Provider defaults may still differ.',
            'metrics':metrics,'inference_errors':errors,'manifest':identity}
    atomic_json(out/'comparison.json',report)
    micro=metrics.get('micro',{})
    print('RESULT:',done,'/',len(selected),'micro-F1={:.2f}%'.format(100*micro.get('f1',0)))
    print('RECOVERY overrides:',recovered,'empty final answers:',empty_responses,'finish_reason=length:',truncated)
    print('Report:',out/'comparison.json')
    if done<len(selected):
        print('INCOMPLETE: rerun identical command to resume missing documents; never mixes with production data')

if __name__=='__main__':main()
