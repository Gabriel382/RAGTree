#!/usr/bin/env python3
"""RAGTree original OG-RAG + Chunk-O-RAG strategies; explicit THREE-shot OpenRouter run.

This is a controlled THREE-SHOT EXTENSION, not a byte-for-byte original notebook
reproduction: the original OG-RAG launcher never passes examples; the original
Chunk-O-RAG collector interprets --shot-type all literally and can collect 0.
Both original strategies, retrieval, formatting, JSON parsing and normalization
are otherwise called unchanged. Runs five datasets smallest first, prints a
separate micro-F1 as soon as each method-dataset finishes, with atomic resume.

No API calls without --execute. No modifications to original RAGTree modules.
The DocRED OG-RAG P-code key alias repair is an explicitly marked, optional
postprocessing correction (the original zero predictions are retained separately).
The archived original base_strategy and OG-RAG launcher are loaded in-process
from checked SHA-256 copies when installed repo files have drifted.
Run from RAGTree repository root; see packaged README.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib import request, error

MODEL = 'openai/gpt-oss-20b'
API = 'https://openrouter.ai/api/v1/chat/completions'
OUTPUT = 'results/kbs_provider_ab/original_ontology_methods_three_shots'
ARCHIVED_SHA = {
    'configs/default.yaml': '0adbcde5ee96d1db65ce18128d74322a541a6f8e4115e49bc5dc83c35a7e5144',
    'ragtree/processing/orchestrators/relations_runner.py': 'c016ebb7b4341beceb855c3581b21c7bed6377811f10cf19f037b93c38bea1f1',
    'scripts/run_ograg_relations.py': 'b58d373dc2963551b0bca5ea63cdfcbe71b7016ebaf6b207b0d241bc348b034e',
    'scripts/run_chunk_orag_relations.py': '40015030e3032c5016456a766a4de0f2d902a105d334a0462dbb2aa382b8f3c2',
    'ragtree/processing/rag/strategies/ograg_relations.py': '1cdf233971d16923c16a5c2f16bc49e907851d5e57648deb12b44f312e37525f',
    'ragtree/processing/rag/strategies/chunk_orag_relations.py': '85a6fad6acdf146fcaf25e2149830d1c4c2a5c0676fea0e31639550aae28dea0',
    'ragtree/ontologies/retrieval/chunk_orag_retriever.py': 'f86a0718e2b4b579f81d8904c4dc6fbf3c985a5fcaeab7eba839e2be3a63d13a',
    'ragtree/evaluation/relations/runner.py': '5da8b097e2ef7490145a2bd093c50e0ee8b6650fafbc487696db6376214a5f7a',
    'ragtree/evaluation/relations/metrics.py': 'c690210d8aec07d999cdc1a5b6fa9634db1d6833559932b4175fa4a5757a8709',
    'ragtree/processing/rag/base_strategy.py': '72d3677916e4c8e96a08f2f8b4fe72bf2413d008114c1061d1b0226eef68ae96',
}

# Order is deliberately ascending by EVALUATED dataset size.
DATASETS = [
    dict(name='eventstoryline', count=443, split='all', ontology='owltime',
         linked='eventstoryline_olink_llm_embedding_onto_owltime.jsonl',
         index='owltime/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=5e35260c5c36',
         shots=('train', 'all')),
    dict(name='fincausal', count=967, split='all', ontology='fibocoreplus',
         linked='fincausal_olink_llm_embedding_onto_fibocoreplus.jsonl',
         index='fibocoreplus/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=ceb6e240dbb6',
         shots=('train.csv', 'train', 'all')),
    dict(name='docred_causal', count=998, split='dev', ontology='docredontology',
         linked='docred_causal_olink_llm_embedding_onto_docredontology.jsonl',
         index='docredontology/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=36863800a0d8',
         shots=('train', 'dev')),
    dict(name='causalbank', count=1080, split='all', ontology='wordnetfull',
         linked='causalbank_olink_llm_embedding_onto_wordnetfull.jsonl',
         index='wordnet/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=05764d42922d',
         shots=('resulted_from', 'all')),
    dict(name='maven_ere', count=3516, split='all', ontology='EventKG',
         linked='maven_ere_olink_llm_embedding_onto_EventKG.jsonl',
         index='EventKG/BAAI__bge-m3/hier_sizes=512-128_leaf=1_sha=5b25e82e8316',
         shots=('train.csv', 'train', 'all')),
]


def dumps(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def sha(x):
    data = x if isinstance(x, bytes) else dumps(x).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def atomic_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, p)


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load original source: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install_original_base_strategy(repo):
    """Load archived base_strategy under its canonical import name, in-memory only.

    Both ontology methods inherit its BaseRelationStrategy and expect its
    normalization and LLM client adapter. Loading the installed file despite
    a hash mismatch would make the supposed original-method test invalid.
    """
    canonical = 'ragtree.processing.rag.base_strategy'
    archive_path = (repo / 'kbs_archived_original_base_strategy.py').resolve()
    actual = sha(archive_path.read_bytes()) if archive_path.is_file() else 'MISSING'
    if actual != ARCHIVED_SHA['ragtree/processing/rag/base_strategy.py']:
        raise RuntimeError('STOP BEFORE API REQUEST: verified archived base_strategy is missing/modified')
    module = sys.modules.get(canonical)
    if module is not None and Path(getattr(module, '__file__', '')).resolve() == archive_path:
        return module
    # The normal installed module is NOT changed on disk. Only this Python
    # process resolves the canonical import name to the archived file.
    import importlib
    parent = importlib.import_module('ragtree.processing.rag')
    original = import_path(canonical, archive_path)
    setattr(parent, 'base_strategy', original)
    if sha(Path(original.__file__).read_bytes()) != ARCHIVED_SHA['ragtree/processing/rag/base_strategy.py']:
        raise RuntimeError('Archive import mismatch for base_strategy')
    return original


def original_modules(repo, method, archived_file):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    base = install_original_base_strategy(repo)
    old = import_path('kbs_original_ontology_runner_helpers', archived_file)
    if old.LLMBackendConfig is not base.LLMBackendConfig:
        raise RuntimeError('Original archived runner is not using the archived base strategy LLM config')
    from ragtree.evaluation.relations.runner import evaluate_relations
    if method == 'ograg':
        from ragtree.processing.rag.strategies import ograg_relations as strategy_module
        import importlib
        if not issubclass(strategy_module.OGRagRelationStrategy, base.BaseRelationStrategy):
            strategy_module = importlib.reload(strategy_module)
        Strategy = strategy_module.OGRagRelationStrategy
        Params = strategy_module.OGRagParams
        archive_launcher = (repo / 'kbs_archived_original_ograg_launcher.py').resolve()
        if not archive_launcher.is_file() or sha(archive_launcher.read_bytes()) != ARCHIVED_SHA['scripts/run_ograg_relations.py']:
            raise RuntimeError('STOP BEFORE API REQUEST: archived OG-RAG launcher is missing/modified')
        launcher = import_path('kbs_original_ograg_launcher', archive_launcher)
    else:
        from ragtree.processing.rag.strategies import chunk_orag_relations as strategy_module
        import importlib
        if not issubclass(strategy_module.ChunkORAGRelationStrategy, base.BaseRelationStrategy):
            strategy_module = importlib.reload(strategy_module)
        Strategy = strategy_module.ChunkORAGRelationStrategy
        Params = strategy_module.ChunkORAGParams
        launcher = import_path('kbs_original_chunk_orag_launcher', repo / 'scripts/run_chunk_orag_relations.py')
    if not issubclass(Strategy, base.BaseRelationStrategy):
        raise RuntimeError('Original strategy does not inherit the verified archived base strategy')
    return old, Strategy, Params, launcher, evaluate_relations


def load_rows(path):
    rows = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            obj = json.loads(line)
            rows.append((f'{len(rows):05d}-{sha(obj)[:16]}', obj))
    return rows


def positive(doc):
    relations = doc.get('relations')
    return (isinstance(relations, dict) and any(
        isinstance(v, list) and any(isinstance(p, list) and len(p) >= 2 for p in v)
        for v in relations.values()))


def choose_shots(rows, ds):
    """Three actual labeled docs, favor notebook split then distinct label coverage.

    This selection replaces OG-RAG's missing shot plumbing and Chunk-O-RAG's
    zero-example `all` behavior; the source strategy's formatter is unchanged.
    """
    candidates = [(rid, doc) for rid,doc in rows if positive(doc)]
    chosen_pool = None
    picked_type = None
    for category in ds['shots']:
        group = candidates if category == 'all' else [(rid,d) for rid,d in candidates if d.get('type') == category]
        if len(group) >= 3:
            chosen_pool, picked_type = group, category
            break
    if chosen_pool is None:
        chosen_pool, picked_type = candidates, 'any-labelled'
    if len(chosen_pool) < 3:
        raise RuntimeError(f"{ds['name']}: fewer than 3 genuinely labelled documents ({len(chosen_pool)})")
    # Stable greedy coverage of different relation names, avoiding the all-BECAUSE
    # example bias if both CausalBank relation types are present in the source.
    chosen=[]
    covered=set()
    ranked=list(enumerate(chosen_pool))
    while len(chosen) < 3:
        options=[(pos,item) for pos,item in ranked if item[0] not in {x[0] for x in chosen}]
        def score(option):
            pos,item=option
            rels=item[1].get('relations') or {}
            names={k for k,v in rels.items() if isinstance(v,list) and v and k!='null'}
            return (len(names-covered), -pos)
        winner=max(options,key=score)[1]
        chosen.append(winner)
        rels=winner[1]['relations']
        covered.update(k for k,v in rels.items() if isinstance(v,list) and v and k!='null')
    return chosen, picked_type


class TransportError(Exception):
    pass


class OpenRouter:
    def __init__(self, key, route, timeout, retries, max_tokens, temperature,
                 reasoning_effort, recover_invalid):
        self.key, self.route, self.timeout, self.retries = key,route,timeout,retries
        self.max_tokens, self.temperature, self.reasoning_effort = max_tokens,temperature,reasoning_effort
        self.recover_invalid = recover_invalid

    @staticmethod
    def answer(response):
        choice = (response.get('choices') or [{}])[0]
        msg = choice.get('message') or {}
        text = msg.get('content')
        if isinstance(text,list):
            text = '\n'.join(str(x.get('text','')) for x in text if isinstance(x,dict))
        return text if isinstance(text,str) else ''

    def send(self, body):
        data = dumps(body).encode('utf-8')
        for attempt in range(self.retries + 1):
            req = request.Request(API, data=data, method='POST', headers={
                'Authorization':'Bearer '+self.key,
                'Content-Type':'application/json',
                'X-Title':'RAGTree original OG-RAG and Chunk-O-RAG three shot',
            })
            try:
                with request.urlopen(req,timeout=self.timeout) as r:
                    return json.load(r)
            except error.HTTPError as e:
                msg = e.read(1024).decode('utf-8',errors='replace')
                if e.code in (408,429,500,502,503,504) and attempt < self.retries:
                    time.sleep(min(30,2**(attempt+1)));continue
                raise TransportError(f'HTTP {e.code}: {msg[:650]}') from e
            except (OSError,TimeoutError) as e:
                if attempt < self.retries:
                    time.sleep(min(30,2**(attempt+1)));continue
                raise TransportError(f'Network: {e}') from e
        raise AssertionError('unreachable')

    def call(self,messages):
        body={'model':MODEL,'messages':messages}
        if self.max_tokens is not None:body['max_tokens']=self.max_tokens
        if self.temperature is not None:body['temperature']=self.temperature
        if self.reasoning_effort is not None:body['reasoning_effort']=self.reasoning_effort
        if self.route == 'preferred':
            body['provider']={'order':['coreweave','deepinfra'],'allow_fallbacks':True}
        elif self.route in ('coreweave','deepinfra'):
            body['provider']={'only':[self.route],'allow_fallbacks':False}
        response=self.send(body)
        txt=self.answer(response)
        final_body=body
        attempts=[dict(max_tokens=body.get('max_tokens'),
                       finish_reason=(response.get('choices') or [{}])[0].get('finish_reason'),
                       empty=not bool(txt.strip()))]
        # Optional DIFFERENT decoding protocol. Default is strictly transport-only.
        if self.recover_invalid:
            def seems_valid(text):
                s=re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip(), flags=re.I)
                try:
                    return isinstance(json.loads(s),dict)
                except Exception:
                    return False
            if not seems_valid(txt):
                for cap in (4096,8192):
                    retry=dict(body,max_tokens=cap,reasoning_effort='low')
                    res=self.send(retry)
                    s=self.answer(res)
                    attempts.append(dict(max_tokens=cap,
                                         finish_reason=(res.get('choices') or [{}])[0].get('finish_reason'),
                                         empty=not bool(s.strip())))
                    response, txt, final_body=res,s,retry
                    if seems_valid(s):break
        return dict(answer=txt,response=response,body=final_body,attempts=attempts)


class EchoClient:
    """For running original strategy postprocessing without making a second API call."""
    answer_text = ''
    def chat(self,messages):
        return self.answer_text


class CachedChunks:
    def __init__(self,chunks):self.chunks=chunks
    def retrieve(self,query,*,top_k=8):return self.chunks


def verify_sources(repo,config_file,archived_file,method,strict):
    """Require exact original code for every runtime dependency.

    Only two previously observed source drifts are safely handled: the
    archived original base_strategy and the archived OG-RAG launcher. Their
    original copies must match source SHA and are loaded in-process. Any
    other drift still blocks all inference unless explicitly overridden.
    """
    watched=(['scripts/run_ograg_relations.py','ragtree/processing/rag/strategies/ograg_relations.py']
             if method=='ograg' else ['scripts/run_chunk_orag_relations.py',
             'ragtree/processing/rag/strategies/chunk_orag_relations.py',
             'ragtree/ontologies/retrieval/chunk_orag_retriever.py'])
    watched+=['ragtree/processing/rag/base_strategy.py','ragtree/evaluation/relations/runner.py',
              'ragtree/evaluation/relations/metrics.py']
    archive_substitutes={
        'ragtree/processing/rag/base_strategy.py':'kbs_archived_original_base_strategy.py',
        'scripts/run_ograg_relations.py':'kbs_archived_original_ograg_launcher.py',
    }
    statuses={}
    isolated={}
    mismatched=[]
    for rel in watched:
        f=repo/rel
        installed = sha(f.read_bytes()) if f.is_file() else 'MISSING'
        statuses[rel]=installed
        if installed == ARCHIVED_SHA[rel]:
            continue
        if rel in archive_substitutes:
            archived_copy=repo/archive_substitutes[rel]
            if archived_copy.is_file() and sha(archived_copy.read_bytes()) == ARCHIVED_SHA[rel]:
                isolated[rel]=str(archived_copy.resolve())
                continue
        mismatched.append(rel)
    # ALWAYS verify the isolated files, even if the installed source happens
    # to match, because the runner always loads these archive copies.
    required_archive_paths={'ragtree/processing/rag/base_strategy.py':'kbs_archived_original_base_strategy.py'}
    if method=='ograg':
        required_archive_paths['scripts/run_ograg_relations.py']='kbs_archived_original_ograg_launcher.py'
    for rel,basename in required_archive_paths.items():
        archive=repo/basename
        if not archive.is_file() or sha(archive.read_bytes()) != ARCHIVED_SHA[rel]:
            mismatched.append('archived copy '+basename)
    archived_sha=sha(archived_file.read_bytes()) if archived_file.is_file() else 'MISSING'
    cfg_sha=sha(config_file.read_bytes()) if config_file.is_file() else 'MISSING'
    if archived_sha != ARCHIVED_SHA['ragtree/processing/orchestrators/relations_runner.py']:
        mismatched.append('archived runner')
    if cfg_sha != ARCHIVED_SHA['configs/default.yaml']:
        mismatched.append('original YAML')
    if mismatched:
        print(f'  SOURCE CHECK {method}: DIFFERENCES: '+', '.join(mismatched),flush=True)
    else:
        print(f'  SOURCE CHECK {method}: PASS'+(' (using verified archived copies)' if isolated else ''),flush=True)
    for rel,archive in isolated.items():
        print(f'    INSTALLED DRIFT: {rel} -> isolated original {Path(archive).name}; installed file untouched',flush=True)
    if strict and mismatched:
        raise RuntimeError('STOP BEFORE API REQUEST: original source mismatch: '+', '.join(mismatched))
    if archived_sha != ARCHIVED_SHA['ragtree/processing/orchestrators/relations_runner.py']:
        raise RuntimeError('Cannot use modified archived original runner')
    return dict(statuses=statuses, isolated_archive_substitutions=isolated,
                archived_runner_sha=archived_sha, config_sha=cfg_sha, mismatched=mismatched)


def preflight(a,repo,config_file,methods,datasets):
    if not config_file.is_file():raise RuntimeError('Missing original YAML '+str(config_file))
    archived_file=repo/'kbs_archived_original_relations_runner.py'
    if not archived_file.is_file():raise RuntimeError('Missing original runner '+str(archived_file))
    from ragtree.core.config import load_config
    cfg=load_config(config_file)
    src_checks={m:verify_sources(repo,config_file,archived_file,m,not a.allow_source_drift) for m in methods}
    out=[]
    missing=[]
    for ds in datasets:
        path=Path(cfg['datasets']['preprocessed'][ds['name']])
        if not path.is_absolute():path=repo/path
        if not path.is_file():missing.append('raw JSONL '+str(path));continue
        rows=load_rows(path)
        pop=[(rid,d) for rid,d in rows if ds['split']=='all' or d.get('type')==ds['split']]
        if len(pop)!=ds['count']:
            missing.append(f"{ds['name']}: expected {ds['count']} evaluation docs, found {len(pop)}")
        shots,shot_type=choose_shots(rows,ds)
        distinct_ids={str(d.get('document_id') or d.get('id') or rid) for rid,d in shots}
        print(f"  {ds['name']}: eval={len(pop)}, examples=3 from {shot_type}, "
              f"distinct_document_ids={len(distinct_ids)}; "+
              ', '.join(str(x[1].get('document_id') or x[0])[:45] for x in shots),flush=True)
        if len(distinct_ids)<3:
            print('    NOTE: three actual demonstration ROWS, but some share the same document ID. '
                  'Existing checkpoint prompts are kept unchanged; a distinct-IDs protocol '
                  'would require separate inference.',flush=True)
        if 'ograg' in methods:
            linked=repo/'data/preprocessed'/ds['linked']
            if not linked.is_file():missing.append('OG-RAG ontology links '+str(linked))
            onto=Path(cfg['ontology'][ds['ontology']]);onto=onto if onto.is_absolute() else repo/onto
            if not onto.is_file():missing.append('OG-RAG ontology TTL '+str(onto))
        if 'chunk_orag' in methods:
            idx=repo/'data/indices/chunk_orag'/ds['index']
            for fn in ('meta.json','faiss.index','faiss.ids.json','chunks.jsonl'):
                if not (idx/fn).is_file():missing.append('Chunk-O-RAG index '+str(idx/fn))
        out.append(dict(config=ds,path=path,rows=rows,pop=pop,shots=shots,shot_type=shot_type))
    if 'chunk_orag' in methods and a.execute and not a.rescore_only:
        from importlib.util import find_spec
        for package in ('faiss', 'sentence_transformers'):
            if find_spec(package) is None:
                missing.append('Chunk-O-RAG Python dependency '+package+' (install in postdocvenv before any API calls)')
    if missing:
        raise RuntimeError('PREFLIGHT FAILED (no API requests):\n - '+'\n - '.join(missing))
    return cfg, archived_file, src_checks, out


def configure_strategy(ds, method, cfg, a, old, Strategy, Params, repo):
    sections=old.RunnerLLMSections(llm_section=method,prompt_section=method,
                                  system_prompt_key=('ograg_docre' if method=='ograg' else 'chunk_orag_docre'))
    llm=old._build_llm_config_from_yaml(cfg,sections=sections,backend_override='vllm',model_override=None)
    if llm.model != MODEL:
        raise RuntimeError(f'{method}: historical model was {llm.model}, expected {MODEL}')
    class OriginalWithEcho(Strategy):
        def _init_llm_client(self):return EchoClient()
    if method=='ograg':
        c=cfg.get('ograg',{}).get('retrieval',{})
        ttl=Path(cfg['ontology'][ds['ontology']]);ttl=ttl if ttl.is_absolute() else repo/ttl
        kw={'params':Params(ontology_key=ds['ontology'],ontology_ttl_path=ttl,
                           linking_method='llm_embedding',
                           top_k_entities=int(c.get('top_k_entities',6)),
                           max_ontology_lines=int(c.get('max_ontology_lines',200)),
                           include_labels=bool(c.get('include_labels',True)),
                           include_comments=bool(c.get('include_comments',True)),
                           include_types=bool(c.get('include_types',True)))}
        st=OriginalWithEcho(llm,**kw)
        st._ensure_index()  # single thread, original TTL index; safe reuse
        return st, dict(ontology_ttl=str(ttl),ontology_sha=sha(ttl.read_bytes()))
    # Original notebook Chunk-O-RAG uses BAAI/bge-m3 on CPU, top_k=12,
    # max_ctx_chars=6000. The source's reranker and auto_merge CLI arguments are
    # accepted but the prepare function does not forward them to the retriever.
    from ragtree.ontologies.retrieval.chunk_orag_retriever import ChunkORAGRetriever
    idx=repo/'data/indices/chunk_orag'/ds['index']
    retr=ChunkORAGRetriever(idx,embed_model='BAAI/bge-m3',device=a.device)
    st=OriginalWithEcho(llm,retriever=retr,
                        params=Params(top_k=12,max_ctx_chars=6000))
    idx_state={x:dict(size=(idx/x).stat().st_size,sha256=sha((idx/x).read_bytes())) for x in ('meta.json','faiss.ids.json')}
    idx_state['faiss.index_bytes']=(idx/'faiss.index').stat().st_size
    idx_state['chunks.jsonl_bytes']=(idx/'chunks.jsonl').stat().st_size
    return st,dict(index_dir=str(idx),index_state=idx_state,embedding='BAAI/bge-m3',device=a.device,
                   top_k=12,max_ctx_chars=6000)


def contexts_and_messages(st,method,doc,relation_types,shots):
    if method=='ograg':
        ctx=st._build_ontology_context(doc)
        messages=st._build_messages(doc,relation_types,ontology_ctx=ctx,few_shots=shots)
        return (messages,ctx)
    query=st._build_query(doc)
    chunks=st.retriever.retrieve(query,top_k=st.params.top_k)
    ctx=st._format_chunks(chunks)
    messages=st._build_extraction_messages(doc,relation_types,ontology_chunk_ctx=ctx,few_shots=shots)
    return messages,chunks


def original_parse(st,method,doc,reltypes,shots,cached,answer):
    # Execute the ORIGINAL predict_relations(), including its own parsing,
    # normalization and output filtering, with ontology retrieval cached from
    # precisely the same prompt-building invocation. No second model request.
    st.llm_client.answer_text=answer
    if method=='ograg':
        original=st._build_ontology_context
        st._build_ontology_context=lambda _:cached
        try:
            return st.predict_relations(copy.deepcopy(doc),relation_types=reltypes,few_shots=shots)
        finally:st._build_ontology_context=original
    real=st.retriever
    st.retriever=CachedChunks(cached)
    try:
        return st.predict_relations(copy.deepcopy(doc),relation_types=reltypes,few_shots=shots)
    finally:st.retriever=real


def canonicalize_docred_og_code_keys(raw, allowed):
    """Map unambiguous `P17` model keys to allowed `P17 : country` labels.

    Only use the ORIGINAL PROMPT'S already-allowed schema. Never introduce
    labels that were not allowed, or guess a label from a document's gold pairs.
    Unknown and ambiguous short codes are deliberately dropped.
    """
    if not isinstance(raw, dict):
        return {}, {'mapped_keys': 0, 'mapped_pairs': 0, 'unknown_keys': 0, 'ambiguous_keys': 0}
    allowed = [x for x in allowed if isinstance(x, str)]
    allowed_set = set(allowed)
    code_map = defaultdict(list)
    for canonical in allowed:
        m = re.match(r'^(P\d+)\s*:\s*\S', canonical)
        if m:
            code_map[m.group(1)].append(canonical)
    output = {}
    stats = Counter()
    for label, value in raw.items():
        if label in allowed_set:
            target = label
        elif isinstance(label, str) and re.fullmatch(r'P\d+', label.strip()):
            matches = code_map.get(label.strip(), ())
            if len(matches) != 1:
                stats['ambiguous_keys' if matches else 'unknown_keys'] += 1
                continue
            target = matches[0]
            stats['mapped_keys'] += 1
            if isinstance(value, list):
                stats['mapped_pairs'] += len(value)
        else:
            stats['unknown_keys'] += 1
            continue
        if isinstance(value, list):
            output.setdefault(target, []).extend(value)
    return output, {k: int(stats[k]) for k in ('mapped_keys','mapped_pairs','unknown_keys','ambiguous_keys')}


def canonicalized_docred_og_predictions(Strategy, doc, saved_record):
    """Rerun ORIGINAL parsing + endpoint validation offline, with key aliases.

    No LLM, no TTL access, no network and no modification of saved predictions.
    The OG-RAG original source supplies the parser, ID matching and filters.
    """
    formatter = Strategy.__new__(Strategy)  # no init, LLM, ontology or embedding
    allowed = saved_record.get('relation_types') or []
    raw = formatter._extract_json_object(saved_record.get('response_text') or '')
    mapped, stats = canonicalize_docred_og_code_keys(raw, allowed)
    normalized = formatter._normalize_pred_endpoints_to_entity_ids(
        doc, mapped, allowed, keep_debug=False
    )
    result = formatter._normalize_relation_dict(normalized, allowed)
    stats['raw_pairs'] = sum(len(v) for v in raw.values() if isinstance(v,list)) if isinstance(raw,dict) else 0
    stats['normalized_pairs'] = sum(len(v) for v in result.values())
    stats['parse_failed'] = int(raw is None)
    return result, stats


def evaluate_without_demonstrations(out, path, selected, demonstration_ids,
                                    source_predictions, evaluate, split, label):
    """Score saved raw predictions on rows not used as demonstrations.

    Filters EVALUATION ROWS only: never modifies prompts, records or inference.
    Uses the original evaluator with the same selected order and gold source.
    """
    number_overlap=sum(rid in demonstration_ids for rid,_ in selected)
    if number_overlap==0:
        return None
    if number_overlap==len(selected):
        return None
    output_dir=out/'evaluations_without_demonstrations'
    output_dir.mkdir(parents=True,exist_ok=True)
    filtered_path=output_dir/(label+'_predictions.jsonl')
    tmp=filtered_path.with_suffix('.jsonl.tmp')
    count=0; kept=0
    with source_predictions.open(encoding='utf8') as src, tmp.open('w',encoding='utf8') as dst:
        for line in src:
            if not line.strip():continue
            if count>=len(selected):
                raise RuntimeError('Evaluation row-count overflow')
            if selected[count][0] not in demonstration_ids:
                dst.write(line)
                kept+=1
            count+=1
    if count!=len(selected) or kept!=(len(selected)-number_overlap):
        raise RuntimeError('Filtered evaluator input count mismatch')
    os.replace(tmp,filtered_path)
    metrics=evaluate(gold_path=path,pred_path=filtered_path,
                     doc_type_filter=split,ignore_labels=['null'])
    if metrics.get('counts',{}).get('num_docs_eval')!=kept:
        raise RuntimeError('Filtered evaluator scored unexpected documents')
    atomic_json(output_dir/(label+'_comparison.json'),dict(
        selected=kept,excluded_demonstration_rows=number_overlap,
        evaluation_only=True, extra_api_calls=0,metrics=metrics,
        input_prediction_path=str(source_predictions),
    ))
    return metrics


def score_docred_og_alias_only(repo, out, path, selected, evaluate, Strategy, original_metrics):
    """Save a SEPARATE corrected scorer artifact; raw checkpoint stays intact."""
    sidecar = out / 'docred_code_alias_fix'
    sidecar.mkdir(parents=True, exist_ok=True)
    prediction_path = sidecar / 'predictions_alias_corrected.jsonl'
    temp_path = sidecar / 'predictions_alias_corrected.jsonl.tmp'
    totals = Counter()
    with temp_path.open('w', encoding='utf8') as stream:
        for rid, doc in selected:
            record = read_json(out / 'records' / (rid + '.json'))
            predicted, stats = canonicalized_docred_og_predictions(Strategy, doc, record)
            totals.update(stats)
            entry = dict(doc)
            entry['pred_relations'] = predicted
            stream.write(json.dumps(entry,ensure_ascii=False)+'\n')
    os.replace(temp_path, prediction_path)
    corrected = evaluate(gold_path=path, pred_path=prediction_path,
                         doc_type_filter='dev',ignore_labels=['null'])
    if corrected.get('counts',{}).get('num_docs_eval') != len(selected):
        raise RuntimeError('DocRED alias evaluator scored the wrong population')
    payload = dict(dataset='docred_causal', method='ograg',
                   mode='strict_p_code_alias_postprocessing',
                   change='Map only unambiguous short Wikidata P codes to one label in the original allowed schema before ORIGINAL OG-RAG entity normalization',
                   generation_changes=False, extra_api_calls=0,
                   original_unchanged_metrics=original_metrics,
                   metrics=corrected,
                   audit_counts=dict(totals),
                   documents_scored=len(selected),
                   source_checkpoint=str(out/'records'),
                   warnings=['Gold-derived original per-document label schema is retained',
                             'Demonstration-overlap policies are unchanged',
                             'This is a postprocessing-corrected protocol, not exact-original OG-RAG normalization'])
    return corrected,dict(totals),sidecar/'comparison_alias_corrected.json',prediction_path,payload


def docred_augment(old, reltypes, rel_info):
    return old._augment_docred_relation_types(reltypes,rel_info) if rel_info is not None else reltypes


def run_dataset_method(a,repo,cfg,archived_file,source_check,info,method):
    ds=info['config'];name=ds['name'];path=info['path'];shots_with_ids=info['shots']
    shots=[copy.deepcopy(d) for _,d in shots_with_ids]
    original_shot_ids={rid for rid,_ in shots_with_ids}
    population=info['pop']
    overlaps=sum(rid in original_shot_ids for rid,_ in population)
    if a.exclude_demonstrations:
        population=[(rid,doc) for rid,doc in population if rid not in original_shot_ids]
    selected=population if a.sample=='all' else population[:int(a.sample)]
    scored_overlap=sum(rid in original_shot_ids for rid,_ in selected)
    old,Strategy,Params,launcher,evaluate=original_modules(repo,method,archived_file)
    linked=repo/'data/preprocessed'/ds['linked']
    source_ontology=None
    link_map={}
    if method=='ograg':
        # Exact original OG-RAG launcher behavior: external ontology_links mapped
        # by document_id and merged into a copy of each RAW input document.
        link_map=launcher._load_jsonl_doc_map(linked,'ontology_links')
    source_hash=sha(path.read_bytes())
    identity={
        'dataset':name,'method':method,'source_sha256':source_hash,
        'source_checks':source_check,'original_yaml_sha256':sha(a.config.read_bytes()),
        'linked_source_sha256':sha(linked.read_bytes()) if method=='ograg' else None,
        'shot_type':info['shot_type'],'shot_requested':3,'shot_effective':3,
        'shot_row_ids':[rid for rid,_ in shots_with_ids],
        'shot_sha256':[sha(doc) for doc in shots],
        'shot_overlap_evaluation_population':overlaps,
        'evaluate_split':ds['split'],
        'exclude_demonstrations':a.exclude_demonstrations,
        'model':MODEL,'provider_route':a.routing,
        'max_tokens':a.max_tokens,'temperature':a.temperature,
        'reasoning_effort':a.reasoning_effort,'recover_invalid':a.recover_invalid,
        'original_strategy_code':True,
        'original_notebook_behavior_changed':['three nonempty demonstrations for all datasets',
            'OG-RAG launcher now passes the strategy few_shots argument',
            'Chunk-O-RAG literal all selector is replaced with 3 labeled source examples'],
    }
    label='original_generation' if all(x is None for x in (a.max_tokens,a.temperature,a.reasoning_effort)) else 'generation_override'
    if a.recover_invalid:label+='_recover_invalid'
    if a.exclude_demonstrations:label+='_heldout'
    out=repo/OUTPUT/name/method/a.routing/label
    manifest=out/'manifest.json'
    if manifest.is_file():
        if read_json(manifest) != identity:
            raise RuntimeError(f'Checkpoint identity differs: {manifest}; do not overwrite a previous experiment.')
    elif a.execute:
        atomic_json(manifest,identity)
    pending=[]
    for rid,d in selected:
        stored=out/'records'/(rid+'.json')
        if stored.is_file():
            rec=read_json(stored)
            if rec.get('row_id')!=rid or rec.get('source_sha256')!=sha(d):
                raise RuntimeError('Checkpoint/source mismatch: '+str(stored))
        else:pending.append((rid,d))
    if getattr(a,'rescore_only',False) and pending:
        raise RuntimeError(f'RESCORE-ONLY safety stop: {name}/{method} has {len(pending)} '
                           'missing saved predictions. No API request was made.')
    print(f'\n[{name} / {method}] selected={len(selected)} demos=3 overlap={overlaps} '
          f'scored_overlap={scored_overlap} cached={len(selected)-len(pending)} pending={len(pending)}',flush=True)
    print('  output:',out,flush=True)
    if not a.execute:
        print('  DRY RUN — no inference calls and no embedding model loaded',flush=True)
        return None
    if not pending:
        print('  Rescoring all completed checkpoint records, no API calls.',flush=True)
    key=os.environ.get('OPENROUTER_API_KEY')
    if not key and pending:
        raise RuntimeError('OPENROUTER_API_KEY missing; source ~/.config/ragtree/openrouter.env')
    # Instantiate expensive ontology embedding ONLY if pending docs require it.
    st=None;extra=None
    if pending:
        st,extra=configure_strategy(ds,method,cfg,a,old,Strategy,Params,repo)
    elif (out/'comparison.json').is_file():
        extra=read_json(out/'comparison.json').get('ontology_retrieval')
    rel_info=None
    if pending and method=='chunk_orag' and name=='docred_causal':
        try:rel_info=old._load_docred_rel_info(cfg)
        except Exception as exc:
            print('  NOTE: original Chunk-O-RAG DocRED rel_info unavailable, using original fallback:',exc,flush=True)
    api=OpenRouter(key or '',a.routing,a.timeout,a.retries,a.max_tokens,a.temperature,
                   a.reasoning_effort,a.recover_invalid)
    def worker(item):
        rid,d,messages,cache,reltypes=item
        result=api.call(messages)
        return rid,d,result,cache,reltypes,messages
    wave_no=0
    all_errors={}
    # First request is isolated as a safety precheck, then the rest use 12 workers.
    while pending:
        wave_no+=1
        raw_wave=pending[:(1 if wave_no==1 else a.batch)]
        pending=pending[len(raw_wave):]
        prepared=[]
        raw_by_id={rid:d for rid,d in raw_wave}
        for rid,source_doc in raw_wave:
            doc=copy.deepcopy(source_doc)
            if method=='ograg':
                docid=doc.get('document_id') or doc.get('id')
                if docid in link_map:doc['ontology_links']=link_map[docid]
            rt=old._determine_relation_types_for_doc(doc,None)
            if method=='chunk_orag' and name=='docred_causal':
                rt=docred_augment(old,rt,rel_info)
            messages,cache=contexts_and_messages(st,method,doc,rt,shots)
            # Verify ACTUAL formatted prompt includes three demonstrations.
            head='\n'.join(m.get('content','') for m in messages if m.get('role')=='user')
            count=(len(re.findall(r'(?m)^### Demo \d+\s*$',head))
                   if method=='ograg' else len(re.findall(r'(?m)^### Example \d+\s*$',head)))
            if count!=3:
                raise RuntimeError(f'{name}/{method}/{rid}: exactly 3 formatted demos required; got {count}')
            prepared.append((rid,doc,messages,cache,rt))
        errors={};success=0
        with ThreadPoolExecutor(max_workers=min(a.workers,len(prepared))) as pool:
            future_map={pool.submit(worker,x):x[0] for x in prepared}
            for future in as_completed(future_map):
                rid=future_map[future]
                try:
                    rowid,doc,res,cache,rt,messages=future.result()
                    pred=original_parse(st,method,doc,rt,shots,cache,res['answer'])
                    record={'row_id':rid,'document_id':doc.get('document_id') or doc.get('id'),
                            'source_sha256':sha(raw_by_id[rid]),
                            'pred_relations':pred,'relation_types':rt,
                            'prompt_sha256':sha(messages),'request':res['body'],
                            'response_text':res['answer'],
                            'response_provider':res['response'].get('provider'),
                            'response_model':res['response'].get('model'),
                            'finish_reason':(res['response'].get('choices') or [{}])[0].get('finish_reason'),
                            'usage':res['response'].get('usage') or {},
                            'attempts':res['attempts'],'saved_at':time.time()}
                    atomic_json(out/'records'/(rid+'.json'),record)
                    success+=1
                except Exception as exc:
                    errors[rid]=str(exc)[:650]
        all_errors.update(errors)
        print(f'  {method}/{name}: wave {wave_no} saved {success}/{len(raw_wave)}; '
              f'errors={len(errors)}; remaining={len(pending)}',flush=True)
        if errors:
            print('  Errors (sample):',list(errors.items())[:3],flush=True)
            # Do not proceed after a failed wave, to avoid wasting many paid calls.
            break
    if all_errors:
        atomic_json(out/'last_errors.json',all_errors)
        raise RuntimeError(f'{name}/{method}: {len(all_errors)} inference errors; saved progress; '
                           'fix and rerun identical command to resume. No partial F1 published.')
    # Assemble full original-style prediction JSONL only after ALL rows completed.
    missing=[rid for rid,d in selected if not (out/'records'/(rid+'.json')).is_file()]
    if missing:
        raise RuntimeError(f'{name}/{method}: {len(missing)} unfinished rows; rerun to resume.')
    pred_file=out/'original_style_predictions.jsonl'
    tmp=out/'original_style_predictions.jsonl.tmp'
    out.mkdir(parents=True,exist_ok=True)
    empty=0;length=0;recovered=0
    with tmp.open('w',encoding='utf8') as stream:
        for rid,doc in selected:
            record=read_json(out/'records'/(rid+'.json'))
            if not record['response_text'].strip():empty+=1
            if record['finish_reason']=='length':length+=1
            if len(record.get('attempts') or [])>1:recovered+=1
            result=dict(doc)
            result['pred_relations']=record['pred_relations']
            stream.write(json.dumps(result,ensure_ascii=False)+'\n')
    os.replace(tmp,pred_file)
    metrics=evaluate(gold_path=path,pred_path=pred_file,doc_type_filter=ds['split'],ignore_labels=['null'])
    if metrics.get('counts',{}).get('num_docs_eval') != len(selected):
        raise RuntimeError('Evaluator assessed an unexpected document population: '+str(metrics.get('counts')))
    nonoverlap = evaluate_without_demonstrations(
        out,path,selected,original_shot_ids,pred_file,evaluate,
        ds['split'],'original_strict'
    )
    report={'dataset':name,'method':method,'completed':len(selected),'dataset_full_size':len(info['pop']),
            'shot_count':3,'shot_origin':info['shot_type'],
            'demonstration_overlap_population':overlaps,
            'demonstration_overlap_scored':scored_overlap,
            'exclude_demonstrations':a.exclude_demonstrations,
            'empty_answers':empty,'finish_reason_length':length,'decoding_recoveries':recovered,
            'metrics':metrics,'metrics_without_demonstrations':nonoverlap,
            'manifest':identity,'ontology_retrieval':extra,
            'warning':'Original document-derived relation schemas are retained; some demos may overlap evaluation; '
                      'OG-RAG and Chunk-O-RAG originally did not necessarily receive 3 examples in notebook.'}
    atomic_json(out/'comparison.json',report)
    score=100*metrics.get('micro',{}).get('f1',0)
    if name=='docred_causal' and method=='ograg':
        fixed, audit, fixed_report, fixed_predictions, fixed_payload = score_docred_og_alias_only(
            repo,out,path,selected,evaluate,Strategy,metrics
        )
        fixed_nonoverlap = evaluate_without_demonstrations(
            out,path,selected,original_shot_ids,fixed_predictions,evaluate,
            ds['split'],'alias_corrected'
        )
        fixed_payload['metrics_without_demonstrations'] = fixed_nonoverlap
        atomic_json(fixed_report,fixed_payload)
        fixed_score = 100*fixed.get('micro',{}).get('f1',0)
        print(f'\n=== FINISHED {name} / OGRAG: {len(selected)}/{len(selected)} docs; '
              f'ALIAS-CORRECTED MICRO-F1 = {fixed_score:.4f}% '
              f'(original strict keys: {score:.4f}%) ===',flush=True)
        if fixed_nonoverlap is not None:
            print('  alias-corrected F1 EXCLUDING demonstration docs: '
                  f'{100*fixed_nonoverlap["micro"]["f1"]:.4f}%',flush=True)
        print('  alias correction:', audit,flush=True)
        print(f'  ORIGINAL TP={metrics.get("counts",{}).get("tp")} FP={metrics.get("counts",{}).get("fp")} '
              f'FN={metrics.get("counts",{}).get("fn")}',flush=True)
        print(f'  CORRECTED TP={fixed.get("counts",{}).get("tp")} FP={fixed.get("counts",{}).get("fp")} '
              f'FN={fixed.get("counts",{}).get("fn")}',flush=True)
        print('  original report:',out/'comparison.json',flush=True)
        print('  corrected report:',fixed_report,flush=True)
        return fixed_score
    print(f'\n=== FINISHED {name} / {method.upper()}: {len(selected)}/{len(selected)} docs; '
          f'MICRO-F1 = {score:.4f}% ===',flush=True)
    print(f'  TP={metrics.get("counts",{}).get("tp")} '
          f'FP={metrics.get("counts",{}).get("fp")} '
          f'FN={metrics.get("counts",{}).get("fn")} '
          f'empty={empty} truncated={length} recovered={recovered}',flush=True)
    if nonoverlap is not None:
        print('  F1 EXCLUDING demonstration docs: '
              f'{100*nonoverlap["micro"]["f1"]:.4f}%',flush=True)
    print('  report:',out/'comparison.json',flush=True)
    return score


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path('.'))
    parser.add_argument('--config',type=Path,default=Path('kbs_original_ontology_methods_default.yaml'))
    parser.add_argument('--datasets',default='all',help='all or comma-separated dataset names')
    parser.add_argument('--methods',default='both',choices=['both','ograg','chunk_orag'])
    parser.add_argument('--sample',default='all',help='all or first N docs of EACH dataset')
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--batch',type=int,default=48)
    parser.add_argument('--routing',choices=['preferred','coreweave','deepinfra','auto'],default='preferred')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--timeout',type=int,default=240)
    parser.add_argument('--retries',type=int,default=4)
    parser.add_argument('--max-tokens',type=int,default=None)
    parser.add_argument('--temperature',type=float,default=None)
    parser.add_argument('--reasoning-effort',choices=['low','medium','high'],default=None)
    parser.add_argument('--recover-invalid',action='store_true',
                        help='Opt-in 4096/8192 low-reasoning recovery; SEPARATE decoding protocol/results')
    parser.add_argument('--exclude-demonstrations',action='store_true',
                        help='Exclude demonstration docs from scored set if they are also evaluation docs')
    parser.add_argument('--allow-source-drift',action='store_true',
                        help='Disable historical source-fingerprint stop (not recommended)')
    parser.add_argument('--rescore-only',action='store_true',
                        help='With --execute, NEVER call OpenRouter; only rescore fully cached records. Stops if any record is missing.')
    parser.add_argument('--execute',action='store_true',help='Required for paid inference. Dry-run by default.')
    a=parser.parse_args()
    if a.rescore_only and not a.execute:
        parser.error('--rescore-only requires --execute to permit local report writing')
    if a.workers not in range(1,25) or a.batch not in range(1,1001) or a.retries not in range(0,9):
        parser.error('workers 1..24, batch 1..1000, retries 0..8')
    if a.sample != 'all':
        try:
            if int(a.sample)<1:raise ValueError()
        except ValueError:parser.error('--sample must be a positive integer or all')
    repo=a.repo.resolve()
    os.chdir(repo)
    a.config=a.config.resolve()
    methods=['ograg','chunk_orag'] if a.methods=='both' else [a.methods]
    names=[x['name'] for x in DATASETS]
    if a.datasets=='all':datasets=DATASETS
    else:
        requested=[x.strip() for x in a.datasets.split(',') if x.strip()]
        unknown=set(requested)-set(names)
        if unknown:parser.error('Unknown dataset(s): '+', '.join(sorted(unknown)))
        datasets=[x for x in DATASETS if x['name'] in requested]
        if not datasets:parser.error('No datasets selected')
    print('ORIGINAL METHODS + EXPLICIT THREE SHOTS; GPT-OSS-20B / OpenRouter',flush=True)
    print('DATASET ORDER:', ' → '.join(f"{d['name']} ({d['count']})" for d in datasets),flush=True)
    print('METHODS:', ' then '.join(methods),'workers=',a.workers,'batch=',a.batch,flush=True)
    print('PROTOCOL NOTE: 3 demonstrations change the original notebook OG-RAG/Chunk-O-RAG behavior.',flush=True)
    print('DOCRED OG-RAG NOTE: raw P-code keys are postprocessed in a SEPARATE alias-corrected evaluation; original predictions preserved.',flush=True)
    print('PREFLIGHT (all selected datasets/methods checked before first paid request):',flush=True)
    cfg,archived,source_checks,infos=preflight(a,repo,a.config,methods,datasets)
    if not a.execute:
        print('\nDRY RUN PASS — no API requests or expensive embedding models loaded. Add --execute.',flush=True)
        return
    summary={}
    for info in infos:
        name=info['config']['name']
        summary[name]={}
        for method in methods:
            summary[name][method]=run_dataset_method(a,repo,cfg,archived,source_checks[method],info,method)
        print(f'\n##### DATASET COMPLETE: {name} #####',flush=True)
        for method,score in summary[name].items():print(f'  {method}: F1={score:.4f}%',flush=True)
    suffix=('_'+methods[0] if len(methods)==1 else '')
    summary_name=(f'summary_all_completed{suffix}.json' if a.sample=='all'
                  else f'summary_sample_{a.sample}_completed{suffix}.json')
    output=repo/OUTPUT/summary_name
    atomic_json(output,{'results_f1_percent':summary,'dataset_order':[x['config']['name'] for x in infos],
                        'methods':methods,'sample':a.sample,'complete_for_selected_sample':True,
                        'full_dataset_population':a.sample=='all',
                        'docred_ograg_score_mode':('strict_unambiguous_pcode_alias_postprocessing'
                            if 'ograg' in methods and 'docred_causal' in summary else 'not_applicable'),
                        'other_scores': 'original_strict_postprocessing',
                        'without_demonstration_metrics':'available as separate per-method report',
                        'warning':'Demonstration selection and gold-derived document label schemas preserved; '
                                  'the strict DocRED OG-RAG raw score remains in its original comparison.json.'})
    print('\nALL REQUESTED EXPERIMENTS FINISHED:',output,flush=True)
    for name,row in summary.items():print(name,', '.join(f'{k}={v:.4f}%' for k,v in row.items()),flush=True)

if __name__=='__main__':main()
