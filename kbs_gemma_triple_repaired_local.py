#!/usr/bin/env python3
"""Triple KG-RAG with a verified Edge dataclass compatibility repair; local Gemma.

Only the edge accessor is repaired; notebook parameters, graph files, prompt formatting,
parser and official evaluator remain unchanged. Transport, explicit demonstration
selection and checkpointing are external wrappers. The original source supplies
per-document gold relation keys, and gold-derived graph artifacts may overlap
with evaluation data. Results MUST be described as a 3-shot extension, NOT as
an independent or byte-for-byte reproduction of the original vLLM notebook.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from urllib import request, error

from kbs_gemma_kg_support import MODEL, LocalGemma, native_valid, diagnostics, audit_population, model_check
ARCHIVE = Path(__file__).resolve().parent / 'kbs_kgrag_original'

DATASETS = {
    'eventstoryline': {'eval_type': 'all', 'n_eval': 443, 'kg_type': 'full', 'kg_limit': 10,
                       'kg': 'data/kg/eventstoryline__types=full_skip=0_limit=10__kg.json',
                       'shot_type': 'all', 'history': {'community': 7.99, 'triple': 5.14}},
    'fincausal': {'eval_type': 'all', 'n_eval': 967, 'kg_type': 'train.csv', 'kg_limit': None,
                  'kg': 'data/kg/fincausal__types=train.csv_skip=0_limit=None__kg.json',
                  'shot_type': 'train.csv', 'history': {'community': 97.98, 'triple': 97.88}},
    'docred_causal': {'eval_type': 'dev', 'n_eval': 998, 'kg_type': 'train_annotated', 'kg_limit': None,
                      'kg': 'data/kg/docred_causal__types=train_annotated_skip=0_limit=None__kg.json',
                      'shot_type': 'dev', 'history': {'community': 0.81, 'triple': 15.69}},
    'causalbank': {'eval_type': 'all', 'n_eval': 1080, 'kg_type': 'resulted_from', 'kg_limit': None,
                   'kg': 'data/kg/causalbank__types=resulted_from_skip=0_limit=None__kg.json',
                   'shot_type': 'resulted_from', 'history': {'community': 0.87, 'triple': 0.64}},
    'maven_ere': {'eval_type': 'all', 'n_eval': 3516, 'kg_type': 'train', 'kg_limit': None,
                  'kg': 'data/kg/maven_ere__types=train_skip=0_limit=None__kg.json',
                  'shot_type': 'train', 'history': {'community': 6.38, 'triple': 5.53}},
}
METHODS = ('community', 'triple')


def canonical(o: Any) -> str:
    return json.dumps(o, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def sha(o: Any) -> str:
    return hashlib.sha256(o if isinstance(o, bytes) else canonical(o).encode('utf8')).hexdigest()


def file_sha(p: Path) -> str:
    return sha(Path(p).read_bytes())


def read_json(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding='utf8'))


def atomic_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    os.replace(tmp, path)


def load_rows(path: Path):
    out = []
    with Path(path).open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                doc = json.loads(line)
                out.append((f'{len(out):05d}-{sha(doc)[:16]}', doc))
    return out


def doc_id(d: dict) -> str:
    return str(d.get('document_id') or d.get('id') or '')


def has_gold(d: dict) -> bool:
    rels = d.get('relations')
    return isinstance(rels, dict) and any(
        k != 'null' and isinstance(v,list) and any(isinstance(pair,(list,tuple)) and len(pair)==2 for pair in v)
        for k,v in rels.items())


def three_shots(rows, desired_type):
    """Match our previously executed OntoRAG/BYOKG row-level greedy coverage.

    Original `shot-type all` literal often returned zero, so explicitly select
    three actual positive rows from the scored corpus instead. FinCausal may
    have 3 rows but only 2 distinct document identifiers. This is reported.
    """
    positives = [(rid,d) for rid,d in rows if has_gold(d)]
    pool = [(rid,d) for rid,d in positives if d.get('type') == desired_type]
    if len(pool) < 3:
        pool = positives
    if len(pool) < 3:
        raise RuntimeError('Cannot collect three labeled demonstration rows')
    covered=set(); selected=[]
    for _ in range(3):
        options=[(i,x) for i,x in enumerate(pool) if x[0] not in {v[0] for v in selected}]
        def score(opt):
            i,(rid,d)=opt
            labels={k for k,v in d.get('relations',{}).items()
                    if k!='null' and isinstance(v,list) and v}
            return (len(labels-covered),-i)
        winner=max(options,key=score)[1]
        selected.append(winner)
        covered.update(k for k,v in winner[1]['relations'].items()
                       if k!='null' and isinstance(v,list) and v)
    return selected


def verify_archived_source(repo: Path):
    mf=read_json(ARCHIVE/'SHA256_MANIFEST.json')
    mismatches=[]; drift=[]
    for relative, hexdigest in mf['files'].items():
        archived=ARCHIVE/relative
        if not archived.is_file() or file_sha(archived)!=hexdigest:
            mismatches.append(relative)
        installed=repo/relative
        if relative.startswith(('ragtree/','configs/','scripts/')) and (
                not installed.is_file() or file_sha(installed)!=hexdigest):
            drift.append(relative)
    if mismatches:
        raise RuntimeError('STOP: archived original source corrupt: '+', '.join(mismatches[:12]))
    sys.path.insert(0,str(ARCHIVE))
    import ragtree
    if not Path(ragtree.__file__).resolve().is_relative_to(ARCHIVE.resolve()):
        raise RuntimeError('STOP: Python imported installed RAGTree, not verified original')
    from ragtree.processing.orchestrators.relations_runner import (
        _build_llm_config_from_yaml, _determine_relation_types_for_doc,
        _augment_docred_relation_types, _load_docred_rel_info, RunnerLLMSections,
    )
    from ragtree.evaluation.relations.runner import evaluate_relations
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    from ragtree.processing.kg_rag.kg_loader import load_local_graphstore
    from ragtree.processing.kg_rag.triple_kg_retriever import (
        TripleKGRetriever, TripleKGRetrieverParams,
    )
    from ragtree.processing.rag.strategies.triple_kg_rag_relations import TripleKGRagRelationStrategy
    print('ORIGINAL SOURCE: VERIFIED ('+str(len(mf['files']))+' SHA-256-checked source files)',flush=True)
    if drift:
        print('INSTALLED SOURCE DRIFT (using isolated archive; installed files untouched):',flush=True)
        for item in drift[:12]:print('  ',item,flush=True)
        if len(drift)>12:print('  ...',len(drift)-12,'more',flush=True)
    return dict(build_llm=_build_llm_config_from_yaml,determine=_determine_relation_types_for_doc,
        augment_docred=_augment_docred_relation_types,load_docred=_load_docred_rel_info,
        sections=RunnerLLMSections,evaluate=evaluate_relations,aggregate=RelationEvalAggregator,
        load_graph=load_local_graphstore,triple_retriever=TripleKGRetriever,
        triple_params=TripleKGRetrieverParams,triple_strategy=TripleKGRagRelationStrategy)


def repaired_retriever_class(base, edge_type):
    class RepairedTripleKGRetriever(base):
        def _edge_tuple(self, edge_id):
            value = super()._edge_tuple(edge_id)
            if value is not None:
                return value
            edges = self.gs._edges
            if not isinstance(edges, list) or not 0 <= edge_id < len(edges):
                return None
            e = edges[edge_id]
            if not isinstance(e, edge_type):
                return None
            if not all(isinstance(v, str) for v in (e.head, e.rel, e.tail)):
                return None
            return e.head, e.rel, e.tail, e.meta if isinstance(e.meta, dict) else {}
    return RepairedTripleKGRetriever


def audit_repair(repo, cfg, ds, imports, proof):
    # Exact same historical graph, document seeds and retrieval parameters.
    from ragtree.processing.kg_rag.kg_retriever import KGRetriever
    spec=DATASETS[ds]
    path=repo/cfg['datasets']['preprocessed'][ds]
    if file_sha(path)!=proof['dataset_sha'] or file_sha(repo/spec['kg'])!=proof['kg_sha']:
        raise RuntimeError('Inputs changed since preflight')
    rows=load_rows(path)
    selected=[(rid,d) for rid,d in rows if spec['eval_type']=='all' or d.get('type')==spec['eval_type']]
    shots=three_shots(rows,spec['shot_type'])
    forbidden=proof['source_ids']|{doc_id(d) for _,d in shots}
    graph=imports['load_graph'](repo/spec['kg'])
    params=imports['triple_params'](max_hops=1,max_triples=120,include_in_edges=True)
    native=imports['original_triple_retriever'](graph,params=params)
    fixed=imports['triple_retriever'](graph,params=params)
    if not graph._edges:raise RuntimeError('Expected nonempty verified historical KG')
    print('EDGE STORAGE',ds,type(graph._edges[0]).__name__, 'native accepts first edge',native._edge_tuple(0) is not None,'repair accepts',fixed._edge_tuple(0) is not None,flush=True)
    if fixed._edge_tuple(0) is None:raise RuntimeError('Edge repair failed')
    c=Counter();examples=[]
    for rid,d in selected:
        seeds=fixed._seed_nodes(d); incident={i for seed in seeds for i in fixed._iter_incident_edge_ids(seed)}
        orig=native.retrieve(d).triples; new=fixed.retrieve(d).triples
        c['docs']+=1;c['docs_with_entities']+=bool(seeds);c['docs_with_seed_in_graph']+=any(x in graph._nodes for x in seeds);c['docs_with_incident_edges']+=bool(incident)
        c['original_nonempty']+=bool(orig);c['repaired_nonempty']+=bool(new);c['repaired_triples']+=len(new)
        if bool(new)!=bool(incident):raise RuntimeError('Incident-edge mismatch '+rid)
        if doc_id(d) not in forbidden:
            c['outside_source_and_demos']+=1;c['outside_source_and_demos_nonempty']+=bool(new)
        if new and len(examples)<3:examples.append({'rid':rid,'document_id':doc_id(d),'triples':new[:2]})
    by=KGRetriever(graph,max_hops=1,max_triples=200,allowed_relations=None)
    bypop=[(rid,d) for rid,d in selected if ds!='eventstoryline' or d.get('type')=='full']
    b=Counter()
    for rid,d in bypop:
        labels=imports['determine'](d,None)
        seeds=by._seed_nodes_from_doc(d)
        raw=by.retrieve(d).triples;filtered=by.retrieve(d,rel_types=labels).triples
        b['docs']+=1;b['docs_with_seed_in_graph']+=any(x in graph._nodes for x in seeds);b['docs_with_outgoing_edges']+=any(graph._out.get(x) for x in seeds);b['unfiltered_nonempty']+=bool(raw);b['schema_filtered_nonempty']+=bool(filtered)
        if doc_id(d) not in forbidden:
            b['outside_source_and_demos']+=1;b['outside_source_and_demos_unfiltered_nonempty']+=bool(raw);b['outside_source_and_demos_filtered_nonempty']+=bool(filtered)
    report=dict(dataset=ds,graph_sha=proof['kg_sha'],dataset_sha=proof['dataset_sha'],triple=dict(c),byokg_seed_diagnostic=dict(b),examples=examples)
    print('TRIPLE EDGE REPAIR AUDIT:',ds,json.dumps(dict(c)),flush=True)
    print('BYOKG SEED AND SCHEMA AUDIT:',ds,json.dumps(dict(b)),flush=True)
    print('TRIPLE EXAMPLES:',ds,json.dumps(examples,ensure_ascii=False),flush=True)
    atomic_json(repo/'results/kbs_kg_retrieval_audit_v3'/f'{ds}.json',report)


def kg_rebuild(path: Path, spec: dict):
    """Use actual original builder functions for an IN-MEMORY content comparison."""
    import importlib.util
    builder=ARCHIVE/'scripts/build_kg_from_preprocessed.py'
    desc=importlib.util.spec_from_file_location('original_kg_builder_for_kgrag',builder)
    obj=importlib.util.module_from_spec(desc)
    sys.modules[desc.name]=obj
    desc.loader.exec_module(obj)
    from ragtree.kg.local_graphstore import LocalGraphStore
    graph=LocalGraphStore(); sourceids=set(); ndocs=0; ntriples=0
    for d in obj._iter_docs(path,doc_types=[spec['kg_type']],skip=0,limit=spec['kg_limit']):
        ndocs+=1;sourceids.add(doc_id(d))
        ent=d.get('entities') or {}
        if isinstance(ent,dict):
            for eid,meta in ent.items():
                if isinstance(eid,str) and isinstance(meta,dict):
                    graph.upsert_node(eid, {'type':meta.get('type'),'mentions':meta.get('mentions',[])})
        for h,r,t,meta in obj._extract_triples_from_doc(d):
            graph.add_edge(h,r,t,meta);ntriples+=1
    stats=dict(num_docs=ndocs,num_triples=ntriples,
               num_nodes=len(graph._nodes),num_edges=len(graph._edges))
    return graph,stats,sourceids


def check_original_kg(repo: Path, dataset_path: Path, ds: str):
    spec=DATASETS[ds]
    p=repo/spec['kg']
    if not p.is_file():
        raise RuntimeError(f'STOP before API: missing historical KG {p}. '
                           'Use the previous BYOKG original KG builder; do not fabricate this graph.')
    payload=read_json(p)
    params=dict(doc_types=spec['kg_type'],skip=0,limit=spec['kg_limit'])
    if payload.get('dataset_key')!=ds or payload.get('params')!=params:
        raise RuntimeError(f'STOP: {ds} KG metadata differs from original notebook: '
                           f'{payload.get("params")} versus {params}')
    graph,stats,ids=kg_rebuild(dataset_path,spec)
    if payload.get('stats')!=stats or payload.get('graph')!=graph.to_dict():
        raise RuntimeError(f'STOP: {ds} KG does not match archived original builder exactly.')
    print(f'  {ds}: HISTORICAL KG PASS: {stats["num_docs"]} gold-source docs, '
          f'{stats["num_edges"]} edges, {stats["num_nodes"]} nodes',flush=True)
    return p,ids,stats


def community_dir(repo: Path, ds: str) -> Path:
    return repo/'data/kg_community'/ds


def community_artifacts(repo: Path, ds: str, kg_path: Path):
    """Verify original builder output presence/provenance; it lacks built-in KG SHA."""
    root=community_dir(repo,ds)
    required=['meta.json','faiss.community.index','faiss.community.ids.json',
              'sentences.jsonl','communities/comm_to_sentences.jsonl',
              'embeddings.node_vectors.npy','embeddings.community_vectors.npy']
    absent=[x for x in required if not (root/x).is_file()]
    if absent:raise FileNotFoundError(f'CommunityRAG index missing/incomplete for {ds}: '+', '.join(absent)
                                      +f' at {root}. Run --build-community-indexes offline.')
    meta=read_json(root/'meta.json')
    expected_kg=kg_path.resolve()
    raw=Path(meta.get('kg_path') or '')
    stored=raw if raw.is_absolute() else (repo/raw)
    if meta.get('dataset_key')!=ds or stored.resolve()!=expected_kg:
        raise RuntimeError(f'STOP: {ds} community index metadata points to a different KG: '
                           +str(meta.get('kg_path'))+' vs '+str(expected_kg))
    if any(meta.get(k)!='BAAI/bge-m3' for k in
           ('node_embed_model','query_embed_model','sentence_embed_model')):
        raise RuntimeError(f'STOP: {ds} community embedder differs from notebook defaults')
    if meta.get('build_sentence_index'):
        for f in ('faiss.sentence.index','faiss.sentence.ids.json'):
            if not (root/f).is_file():raise RuntimeError('Community index incomplete: '+str(root/f))
    if meta.get('num_communities',0)<1:
        raise RuntimeError(f'{ds}: indexed no communities')
    # Compare cheap builder statistics against KG contents. This is not a
    # cryptographic rebuild of the community index, which the original
    # builder does not support, but catches wrong source populations.
    kg_stats=read_json(kg_path).get('stats') or {}
    if meta.get('num_edges')!=kg_stats.get('num_edges'):
        raise RuntimeError(f'STOP: {ds} community-index edge count differs from historical KG: '
                           f'{meta.get("num_edges")} vs {kg_stats.get("num_edges")}')
    fprints={x:file_sha(root/x) for x in required}
    if meta.get('build_sentence_index'):
        for f in ('faiss.sentence.index','faiss.sentence.ids.json','embeddings.sentence_vectors.npy'):
            if not (root/f).is_file():
                raise RuntimeError('Missing original sentence-index artifact: '+str(root/f))
            fprints[f]=file_sha(root/f)
    print(f'  {ds}: COMMUNITY index PASS: {meta["num_communities"]} communities, '
          f'{meta.get("num_sentences")} sentences; original BAAI/bge-m3; '
          f'sentence_FAISS={meta.get("build_sentence_index")}',flush=True)
    print('    INDEX PROVENANCE LIMIT: original meta.json contains KG path but no KG content hash; '
          'the current index construction cannot be cryptographically proven.',flush=True)
    return root,sha(fprints),meta


def build_missing_community_indexes(repo: Path, datasets: list[str]):
    """Invoke the UNMODIFIED archived original index builder; never overwrite existing."""
    for ds in datasets:
        out=community_dir(repo,ds)
        if out.exists():
            if any(out.iterdir()):
                print(f'Community index directory exists, not overwriting: {out}',flush=True)
                continue
        kg=repo/DATASETS[ds]['kg']
        if not kg.is_file():raise RuntimeError('KG missing: '+str(kg))
        cmd=[sys.executable,str(ARCHIVE/'scripts/build_community_kgrag_index.py'),
             '--dataset-key',ds,'--kg-path',DATASETS[ds]['kg'],
             '--output-dir','data/kg_community','--device','cpu']
        print('BUILD (original archived builder; no paid LLM calls):', ' '.join(cmd),flush=True)
        subprocess.run(cmd,check=True,cwd=repo)


def relation_types_for(doc: dict, ds: str, imports: dict, rel_info: dict|None):
    rt=imports['determine'](doc,None)
    if ds=='docred_causal' and rel_info is not None:
        rt=imports['augment_docred'](rt,rel_info)
    return rt


def build_strategy(method: str, llm, imports: dict, retriever):
    # Never change original implementations: just override the API client
    # they initialize. All prompt/retrieval/normalization methods are inherited.
    class FakeLLM:
        def chat(self,messages):
            return ''
    if method=='triple':
        base=imports['triple_strategy']
        class Wrapped(base):
            def _init_llm_client(self):return FakeLLM()
        return Wrapped(llm_config=llm,retriever=retriever,
                       max_sentences_in_prompt=None,max_triples_in_text=80)
    base=imports['community_strategy']
    class Wrapped(base):
        def _init_llm_client(self):return FakeLLM()
    return Wrapped(llm_config=llm,retriever=retriever,
                   params=imports['community_params'](
                       top_communities=3,delta_percent=None,top_sentences=3,
                       lambda_percent=None,use_sentence_faiss=True,max_ctx_chars=3000))


def build_messages(method: str, strategy, doc: dict, relation_types: list[str], shots: list):
    """Original _build_messages, _build_query, retrieval, pruning & evidence formatting.

    The method's own original _few_shot_block inserts 3 labeled examples
    inside the original user prompt. Nothing is reworded or hardcoded.
    """
    demos=[d for _,d in shots]
    if method=='triple':
        fragment=strategy.retriever.retrieve(doc)
        messages=strategy._build_messages(doc,relation_types,fragment,few_shots=demos)
        evidence=dict(retrieved_triples=fragment.to_dict())
    else:
        query=strategy._build_query(doc)
        hits=strategy.retriever.retrieve(query,top_communities=strategy.params.top_communities,
                     delta_percent=strategy.params.delta_percent,
                     top_sentences=strategy.params.top_sentences,
                     lambda_percent=strategy.params.lambda_percent,
                     use_sentence_faiss=strategy.params.use_sentence_faiss)
        context=strategy._format_evidence(hits)
        prompt_types=strategy._prune_relation_types_for_prompt(doc,relation_types,context)
        messages=strategy._build_messages(doc,relation_types,evidence_ctx=context,
                                          prompt_relation_types=prompt_types,few_shots=demos)
        evidence=dict(retrieval_query=query, retrieved_sentences=[asdict(x) for x in hits],
                      evidence_context=context,full_relation_types=relation_types,
                      prompt_relation_types=prompt_types)
    if not isinstance(messages,list) or len(messages)!=2 or messages[0].get('role')!='system' or messages[1].get('role')!='user':
        raise RuntimeError('Original method messages changed unexpectedly')
    if messages[1]['content'].count('### Few-shot example ')!=3 or 'Gold relations (JSON)' not in messages[1]['content']:
        raise RuntimeError('STOP: exact three-shot formatting did not reach original prompt')
    return messages,evidence


def parse_original(strategy, doc: dict, relation_types: list[str], raw: str):
    """The same original strategy parser + entity-ID and relation normalizers.

    Rather than call predict_relations() again (which would re-run costly KG
    retrieval/embedding), run its identical normalization methods once here.
    """
    parsed=strategy._extract_json_object(raw)
    if not isinstance(parsed,dict):
        return {r:[] for r in relation_types}
    try:
        parsed=strategy._normalize_pred_endpoints_to_entity_ids(doc,parsed,relation_types,keep_debug=True)
    except Exception:
        pass  # exactly the original strategy's exception policy
    return strategy._normalize_relation_dict(parsed,relation_types)



def score_population(ds,method,goldpath,population,out,forbidden,source_ids,demo_ids,official_eval,Aggregator,protocol_identity):
    out.mkdir(parents=True,exist_ok=True)
    predictions=out/'predictions.jsonl'
    tmp=out/'predictions.jsonl.tmp'
    total=Aggregator(ignore_labels={'null'}); clean=Aggregator(ignore_labels={'null'})
    usage=Counter();empty=truncated=0
    with tmp.open('w',encoding='utf8') as f:
        for rid,doc in population:
            rec=read_json(out/'records'/(rid+'.json'))
            entry=dict(doc); entry['pred_relations']=rec['pred_relations']
            f.write(json.dumps(entry,ensure_ascii=False)+'\n')
            total.update(gold_relations=doc['relations'],pred_relations=rec['pred_relations'])
            if doc_id(doc) not in forbidden:
                clean.update(gold_relations=doc['relations'],pred_relations=rec['pred_relations'])
            for k in ('prompt_tokens','completion_tokens','total_tokens','cost'):
                v=(rec.get('usage') or {}).get(k)
                if isinstance(v,(int,float)):usage[k]+=v
            empty+=not bool((rec.get('raw_answer') or '').strip())
            truncated+=(rec.get('finish_reason')=='length')
    os.replace(tmp,predictions)
    official=official_eval(gold_path=goldpath,pred_path=predictions,
                          doc_type_filter=DATASETS[ds]['eval_type'],ignore_labels=['null'])
    counts=official['counts']
    if counts.get('num_docs_eval')!=len(population) or (counts['tp'],counts['fp'],counts['fn']) != (
            total.total_tp,total.total_fp,total.total_fn):
        raise RuntimeError('STOP: original official evaluator disagrees with checkpoints or expected population')
    def measure(ag):
        tp,fp,fn=ag.total_tp,ag.total_fp,ag.total_fn
        p=tp/(tp+fp) if tp+fp else 0.0;r=tp/(tp+fn) if tp+fn else 0.0
        f=2*p*r/(p+r) if p+r else 0.0
        return dict(tp=tp,fp=fp,fn=fn,precision_percent=100*p,
                    recall_percent=100*r,f1_percent=100*f,num_docs_seen=ag.num_docs_seen)
    report=dict(dataset=ds,method=method,model=MODEL,sample=len(population),
                original_method_source='verified archived RAGTree implementation',
                protocol='Original notebook graph + Edge accessor compatibility repair + native prompt/parser + 3 labeled example rows',
                protocol_identity=protocol_identity,overall=measure(total),
                excluding_kg_source_and_demonstrations=measure(clean) if clean.num_docs_seen else None,
                scored_kg_source_overlap=sum(doc_id(d) in source_ids for _,d in population),
                scored_demo_overlap=sum(doc_id(d) in demo_ids for _,d in population),
                official_original_evaluator=official,
                observed_usage=dict(usage),empty_answers=empty,truncated_answers=truncated,
                raw_records_directory=str(out/'records'),predictions_path=str(predictions),
                caveats=['Gold relations used to construct KG artifacts and may overlap evaluation documents',
                         'Per-document allowed relation schema is derived from gold relation labels',
                         'Exactly three labeled demonstration rows are added; differs from archived notebook as actually executed',
                         'Non-overlap scoring does not remove shared entities or graph structures',
                         'Community index original meta.json does not embed KG-content hash'])
    report['retrieval_diagnostics']=diagnostics(out,population,forbidden)
    atomic_json(out/'comparison.json',report)
    atomic_json(out/f'comparison_n{len(population)}.json',report)
    return report


def run_one_method(repo, cfg, ds, method, args, imports, verified):
    spec=DATASETS[ds]
    path=repo/cfg['datasets']['preprocessed'][ds]
    if file_sha(path)!=verified['dataset_sha'] or file_sha(repo/spec['kg'])!=verified['kg_sha']:
        raise RuntimeError('STOP: dataset/KG content changed since source preflight')
    if method=='community':
        _,new_fingerprint,_=community_artifacts(repo,ds,repo/spec['kg'])
        if new_fingerprint!=verified['community_sha']:
            raise RuntimeError('STOP: community index contents changed since preflight')
    rows=load_rows(path)
    entire=[(rid,d) for rid,d in rows if spec['eval_type']=='all' or d.get('type')==spec['eval_type']]
    n=len(entire) if args.sample=='all' else int(args.sample)
    if n>len(entire):raise ValueError('sample larger than original evaluation population')
    population=entire[:n]
    shots=three_shots(rows,spec['shot_type'])
    if [sha(d) for _,d in shots]!=verified['shot_hashes']:
        raise RuntimeError('STOP: few-shot selection changed')
    demo_ids={doc_id(d) for _,d in shots}
    source_ids=verified['source_ids']
    forbidden=source_ids|demo_ids
    rel_info=None
    rel_info_sha=None
    if ds=='docred_causal':
        try:
            rel_info=imports['load_docred'](cfg)
            raw_root=next((Path(v) for k,v in cfg['datasets']['raw'].items() if k.lower()=='docred'),None)
            rel_info_sha=file_sha(repo/raw_root/'rel_info.json') if raw_root else None
        except Exception as ex:
            print('  [DocRED] original runner would warn: cannot load rel_info:',ex,flush=True)
    method_name='community_kgrag' if method=='community' else 'triple_kg_rag'
    llm=imports['build_llm'](cfg=cfg,
        sections=imports['sections'](method_name,method_name,method_name+'_docre'),
        backend_override='vllm',model_override=MODEL)
    out_root=args.output_root if args.output_root.is_absolute() else repo/args.output_root
    out=out_root/ds/method/'local_gemma_generation'
    records=out/'records'
    protocol_info=dict(method=method,ds=ds,model=MODEL,edge_accessor='dataclass_compat_v1',selected_eval_type=spec['eval_type'],
        input_sha=verified['dataset_sha'],kg_sha=verified['kg_sha'],
        community_index_sha=verified.get('community_sha') if method=='community' else None,
        rel_info_sha=rel_info_sha,archive_manifest_sha=verified['archive_manifest_sha'],
        shots=[sha(d) for _,d in shots],runner_sha=file_sha(Path(__file__)),support_sha=file_sha(Path(__file__).with_name('kbs_gemma_kg_support.py')),route=args.route,
        generation=dict(max_tokens=args.max_tokens,temperature=args.temperature,
                        reasoning_effort=args.reasoning_effort),
        method_params=dict(top_communities=3,top_sentences=3,max_ctx_chars=3000,
                           max_hops=1,max_triples=120,max_triples_in_text=80))
    pid=sha(protocol_info)
    existing=0;pending=[]
    for rid,d in population:
        p=records/(rid+'.json')
        if p.is_file():
            record=read_json(p)
            if record.get('protocol_sha')!=pid or record.get('rid')!=rid or record.get('doc_sha')!=sha(d):
                raise RuntimeError('STOP: incompatible checkpoint at '+str(p))
            existing+=1
        else:pending.append((rid,d))
    print(f'\n[{ds} / {method}] original notebook score population={len(population)}/{len(entire)}, '
          f'3 shots={len(shots)}, distinct demo IDs={len(demo_ids)}, '
          f'KG overlap={sum(doc_id(d) in source_ids for _,d in population)}, '
          f'cached={existing}, pending={len(pending)}',flush=True)
    print(f'  output: {out}',flush=True)
    if args.rescore_only and pending:
        raise RuntimeError('RESCORE-ONLY: '+str(len(pending))+' missing records; no API calls permitted')
    if not args.execute and not args.rescore_only:
        print('  DRY RUN PASS (no API, no embedding initialization)',flush=True)
        return None
    if pending:
        if args.rescore_only:raise RuntimeError('RESCORE-ONLY disallows inference')
        client=LocalGemma(args)
        if method=='triple':
            gs=imports['load_graph'](repo/spec['kg'])
            retriever=imports['triple_retriever'](gs,params=imports['triple_params'](
                       max_hops=1,max_triples=120,include_in_edges=True))
        else:
            # Load original FAISS retriever and original CPU SentenceTransformer
            # only if there are uncached records to infer.
            retriever=imports['community_retriever'](community_dir(repo,ds),
                      query_embed_model='BAAI/bge-m3',sentence_embed_model='BAAI/bge-m3',query_device='cpu',sentence_device='cpu')
        if method=='triple' and args.sample!='all':
            audit_population(ds+'/triple',entire,retriever.retrieve,forbidden)
        # Shared retriever is read-only. Every call has an independent archived strategy.
        # H.F. embedding on CPU may contend under 12 threads; --workers can be reduced.
        records.mkdir(parents=True,exist_ok=True)
        retrieval_lock=threading.Lock()  # serialize shared SentenceTransformer/FAISS access only
        def infer(item):
            rid,d=item
            st=build_strategy(method,llm,imports,retriever)
            labels=relation_types_for(d,ds,imports,rel_info)
            if method=='community':
                # FAISS/CPU embedder instances are shared across workers.
                # Only retrieval/prompt preparation is serialized; network
                # inference remains parallel across 12 workers.
                with retrieval_lock:
                    messages,evidence=build_messages(method,st,d,labels,shots)
            else:
                messages,evidence=build_messages(method,st,d,labels,shots)
            answer,finish,usage,raw,body=client.chat(messages)
            pred=parse_original(st,d,labels,answer)
            rec=dict(rid=rid,doc_sha=sha(d),protocol_sha=pid,
                pred_relations=pred,native_json_valid=native_valid(st,answer),raw_answer=answer,finish_reason=finish,usage=usage,
                response=raw,messages_sha=sha(messages),messages=messages,
                retrieval=evidence,relation_types=labels,
                generation={k:body.get(k) for k in ('max_tokens','temperature','reasoning_effort')})
            atomic_json(records/(rid+'.json'),rec)
            return rec
        items=list(pending)
        first=items.pop(0)
        first_result=infer(first)
        print('  local single-document precheck saved:',first[0],flush=True)
        wave=0
        while items:
            wave+=1
            tasks=items[:args.batch];items=items[args.batch:]
            errors=[];saved=0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures={pool.submit(infer,item):item[0] for item in tasks}
                for fut in as_completed(futures):
                    try:fut.result();saved+=1
                    except Exception as ex:errors.append((futures[fut],str(ex)))
            print(f'  {ds}/{method}: wave {wave} saved {saved}/{len(tasks)} '
                  f'errors={len(errors)} pending={len(items)}',flush=True)
            if errors:raise RuntimeError('STOP: wave failures (resume safe): '+str(errors[:5]))
    report=score_population(ds,method,path,population,out,forbidden,source_ids,demo_ids,
                            imports['evaluate'],imports['aggregate'],protocol_info)
    main=report['overall'];non=report['excluding_kg_source_and_demonstrations']
    print(f'\n=== FINISHED {ds} / {method.upper()}: {len(population)}/{len(entire)} docs; '
          f'MICRO-F1={main["f1_percent"]:.4f}% ===',flush=True)
    print(f'  TP={main["tp"]} FP={main["fp"]} FN={main["fn"]}; '
          f'empty={report["empty_answers"]}; truncated={report["truncated_answers"]}',flush=True)
    print('  F1 EXCLUDING KG-source and demonstration docs: '+
          (f'{non["f1_percent"]:.4f}% ({non["num_docs_seen"]} docs)' if non else 'N/A'),flush=True)
    print(f'  historical {method}: {spec["history"][method]:.2f}% (different 3-shot/model protocol)',flush=True)
    print('  report:',out/'comparison.json',flush=True)
    return dict(ds=ds,method=method,n_docs=len(population),
                f1_percent=main['f1_percent'],
                nonoverlap_f1=non['f1_percent'] if non else None,
                nonoverlap_docs=non['num_docs_seen'] if non else 0,
                source_overlap=report['scored_kg_source_overlap'],
                historical_f1=spec['history'][method],report=str(out/'comparison.json'))


def main():
    ap=argparse.ArgumentParser(description='(*) Original CommunityRAG + Triple KG-RAG, 5 datasets, 3 examples')
    ap.add_argument('--datasets',choices=['all',*DATASETS],default='all')
    ap.add_argument('--methods',choices=['triple'],default='triple')
    ap.add_argument('--audit-only',action='store_true',help='No model calls; compare original/repaired graph retrieval and BYOKG seed coverage')
    ap.add_argument('--sample',default='20',help='Number of first selected documents or all')
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--batch',type=int,default=48)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--rescore-only',action='store_true',help='No local calls; fail if any checkpoint missing')
    ap.add_argument('--build-community-indexes',action='store_true',
                    help='Use exact original builder only for absent indexes; no API calls')
    ap.add_argument('--config',type=Path,default=ARCHIVE/'configs/default.yaml')
    ap.add_argument('--output-root',type=Path,
                    default=Path('results/kbs_gemma_local_v1/triple_3shot_edge_repaired_v3/out4096'))
    ap.add_argument('--route',choices=['local_gemma_fp8_port8001_thinking_off_v1'],default='local_gemma_fp8_port8001_thinking_off_v1')
    ap.add_argument('--timeout',type=int,default=900)
    ap.add_argument('--retries',type=int,default=3)
    ap.add_argument('--max-tokens',type=int,default=4096,help='Non-historical generation override')
    ap.add_argument('--temperature',type=float,default=0.0,help='Non-historical generation override')
    ap.add_argument('--reasoning-effort',choices=['low','medium','high'],default=None)
    a=ap.parse_args()
    if a.audit_only and (a.execute or a.rescore_only or a.build_community_indexes):ap.error('Audit-only must be read-only with no inference')
    if a.rescore_only and a.execute:ap.error('Do not combine --rescore-only with --execute')
    if a.build_community_indexes and (a.execute or a.rescore_only):
        ap.error('Build indexes separately; never combine with --execute/--rescore-only')
    if a.sample!='all' and (not a.sample.isdecimal() or int(a.sample)<1):
        ap.error('--sample must be all or positive integer')
    if not 1<=a.workers<=64 or not 1<=a.batch<=256:ap.error('workers 1..64, batch 1..256')
    repo=Path.cwd().resolve()
    if not (repo/'ragtree').is_dir():raise RuntimeError('Run in root of your RAGTree repository')
    mf=read_json(ARCHIVE/'SHA256_MANIFEST.json')
    if not a.config.is_file() or file_sha(a.config)!=mf['files']['configs/default.yaml']:
        raise RuntimeError('STOP: original default.yaml missing/modified')
    imports=verify_archived_source(repo)
    from ragtree.kg.local_graphstore import Edge
    imports['original_triple_retriever']=imports['triple_retriever']
    imports['triple_retriever']=repaired_retriever_class(imports['triple_retriever'],Edge)
    import yaml
    cfg=yaml.safe_load(a.config.read_text(encoding='utf8'))
    datasets=list(DATASETS) if a.datasets=='all' else [a.datasets]
    methods=list(METHODS) if a.methods=='both' else [a.methods]
    if 'community' in methods:
        if a.build_community_indexes:
            for ds in datasets:
                p=repo/cfg['datasets']['preprocessed'][ds]
                check_original_kg(repo,p,ds)
            build_missing_community_indexes(repo,datasets)
            print('Original community index preparation step finished; rerun dry preflight.',flush=True)
            return
        try:
            from ragtree.kg.community_kgrag.retriever import CommunityKGRetriever
            from ragtree.processing.rag.strategies.community_kgrag_relations import (
                CommunityKGRAGRelationStrategy,CommunityKGRAGParams)
        except Exception as ex:
            raise RuntimeError('CommunityRAG dependencies missing: install faiss-cpu, '
                'sentence-transformers, and python-louvain. Original importer error: '+str(ex)) from ex
        imports.update(community_retriever=CommunityKGRetriever,
                       community_strategy=CommunityKGRAGRelationStrategy,
                       community_params=CommunityKGRAGParams)
    print('(*) ORIGINAL KG-RAG + 3 labeled examples / Gemma FP8 / local vLLM',flush=True)
    print('DATASET ORDER:', ' -> '.join(f'{ds} ({DATASETS[ds]["n_eval"]})' for ds in datasets),flush=True)
    print('METHODS:', ' then '.join(methods), 'workers=',a.workers,'batch=',a.batch,flush=True)
    print('Edge dataclass compatibility repair; same native traversal, ranking and notebook retrieval knobs.',flush=True)
    print('PREFLIGHT: verify ALL data, historical KGs, community indexes before any local call.',flush=True)
    verified={}
    for ds in datasets:
        spec=DATASETS[ds]
        path=repo/cfg['datasets']['preprocessed'][ds]
        if not path.is_file():raise RuntimeError('Missing input: '+str(path))
        rows=load_rows(path)
        selected=[d for _,d in rows if spec['eval_type']=='all' or d.get('type')==spec['eval_type']]
        if len(selected)!=spec['n_eval']:
            raise RuntimeError(f'STOP: {ds} historical population mismatch: {len(selected)} vs {spec["n_eval"]}')
        shots=three_shots(rows,spec['shot_type'])
        kg_path,source_ids,stats=check_original_kg(repo,path,ds)
        proof=dict(dataset_sha=file_sha(path),kg_sha=file_sha(kg_path),
                   archive_manifest_sha=file_sha(ARCHIVE/'SHA256_MANIFEST.json'),
                   source_ids=source_ids,shot_hashes=[sha(d) for _,d in shots],
                   kg_stats=stats)
        if 'community' in methods:
            _,comm_sha,meta=community_artifacts(repo,ds,kg_path)
            proof['community_sha']=comm_sha
        print(f'  {ds}: EVAL={len(selected)}, KG-source scored overlap='
              f'{sum(doc_id(d) in source_ids for d in selected)}, demos=3 '
              f'({len({doc_id(d) for _,d in shots})} distinct IDs)',flush=True)
        verified[ds]=proof
    print('PREFLIGHT ALL PASS. Installed repo, KGs, indexes remain untouched.',flush=True)
    if a.audit_only:
        for ds in datasets:audit_repair(repo,cfg,ds,imports,verified[ds])
        print('AUDIT COMPLETE: no local LLM or paid API calls',flush=True)
        return
    completed=[]
    for ds in datasets:
        for method in methods:
            result=run_one_method(repo,cfg,ds,method,a,imports,verified[ds])
            if result:
                completed.append(result)
                folder=a.output_root if a.output_root.is_absolute() else repo/a.output_root
                basename='summary_all_completed.json' if a.sample=='all' else f'summary_sample_{a.sample}_completed.json'
                atomic_json(folder/basename,dict(model=MODEL,methods=methods,datasets=datasets,
                                                 protocol='Triple KG-RAG Edge dataclass compatibility repair + exactly 3 labeled rows',
                                                 completed=completed))
                print('  SUMMARY UPDATED:',folder/basename,flush=True)
        if a.execute or a.rescore_only:
            print(f'##### DATASET COMPLETE: {ds} #####',flush=True)
            for r in completed:
                if r['ds']==ds:print(f'  {r["method"]}: F1={r["f1_percent"]:.4f}%',flush=True)
    if completed:
        print('\nALL COMPLETED EXPERIMENTS:',len(completed),'/',len(datasets)*len(methods),flush=True)
    else:
        print('\nDRY RUN COMPLETE: 0 local vLLM calls.',flush=True)


if __name__=='__main__':
    main()
