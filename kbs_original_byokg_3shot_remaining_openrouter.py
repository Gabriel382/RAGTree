#!/usr/bin/env python3
"""(*) BYOKG-RAG, DocRED/CausalBank/MAVEN-ERE, original source + 3-shots + OpenRouter.

The SHA-verified original strategy, retriever, graph and official evaluator are
used without modification. Three gold-labelled in-context demonstrations and
paid API transport/checkpointing are the only inference changes.

CRITICAL EVALUATION LIMITATION: the original notebook constructed the local KG
from each dataset's designated gold-label KG split, then evaluated its notebook-selected documents.
This may lead to extensive or complete direct gold-relation contamination.
The program measures the KG-source overlap and reports non-overlap F1 only when
there are scored non-overlap records. If none exist, it reports N/A (not zero).
The original per-document relation schemas also come from gold labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from urllib import request, error

MODEL = 'openai/gpt-oss-20b'
API = 'https://openrouter.ai/api/v1/chat/completions'
ARCHIVE_ROOT = Path(__file__).resolve().parent / 'kbs_byokg_original'
DATASETS = {
    'docred_causal': {
        'kg_type':'train_annotated', 'shots_type':'dev', 'eval_type':'dev',
        'expected_eval':998,
        'kg_rel':'data/kg/docred_causal__types=train_annotated_skip=0_limit=None__kg.json',
        'historical_f1_percent': None,
    },
    'causalbank': {
        'kg_type':'resulted_from', 'shots_type':'resulted_from', 'eval_type':'all',
        'expected_eval':1080,
        'kg_rel':'data/kg/causalbank__types=resulted_from_skip=0_limit=None__kg.json',
        'historical_f1_percent': None,
    },
    'maven_ere': {
        'kg_type':'train', 'shots_type':'train', 'eval_type':'all',
        'expected_eval':3516,
        'kg_rel':'data/kg/maven_ere__types=train_skip=0_limit=None__kg.json',
        'historical_f1_percent':78.87,
    },
}
DATASET = None  # Set only within one dataset's serial execution.



def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def sha(payload):
    return hashlib.sha256(payload if isinstance(payload, bytes) else canonical(payload).encode('utf8')).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    os.replace(temp,path)


def isolated_original_imports(repo):
    """Verify every bundled archive file, then prepend it before installed repo.

    The installed repository is NEVER patched or overwritten. Only this process
    imports the pristine source package from the bundle; any drift is reported.
    """
    manifest = read_json(ARCHIVE_ROOT / 'SHA256_MANIFEST.json')
    missing, drift=[] , []
    for relative, expected in manifest['files'].items():
        original = ARCHIVE_ROOT/relative
        if not original.is_file() or file_sha(original) != expected:
            missing.append(relative)
        installed = repo/relative
        if relative.startswith(('ragtree/','scripts/','configs/')) and (
                not installed.is_file() or file_sha(installed)!=expected):
            drift.append(relative)
    if missing:
        raise RuntimeError('STOP: bundled original source fingerprint mismatch: '+', '.join(missing))
    if str(ARCHIVE_ROOT) not in sys.path:
        sys.path.insert(0, str(ARCHIVE_ROOT))
    import ragtree
    if not Path(ragtree.__file__).resolve().is_relative_to(ARCHIVE_ROOT.resolve()):
        raise RuntimeError('STOP: imported RAGTree is not the verified original bundle')
    from ragtree.processing.rag.base_strategy import BaseRelationStrategy
    from ragtree.processing.orchestrators.relations_runner import (
        RunnerLLMSections, _build_llm_config_from_yaml,
        _determine_relation_types_for_doc,
    )
    from ragtree.processing.kg_rag.kg_loader import load_local_graphstore
    from ragtree.processing.kg_rag.kg_retriever import KGRetriever
    from ragtree.processing.rag.strategies.kg_rag_relations import KGRagRelationStrategy
    from ragtree.evaluation.relations.runner import evaluate_relations
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    print('ORIGINAL SOURCE: VERIFIED archive (SHA-256 manifest, '+str(len(manifest['files']))+' files)',flush=True)
    if drift:
        print('INSTALLED SOURCE DRIFT (isolated archive used; installed files untouched):',flush=True)
        for x in drift[:15]:print('   ',x,flush=True)
        if len(drift)>15:print('   ...',len(drift)-15,'more',flush=True)
    return (RunnerLLMSections,_build_llm_config_from_yaml,_determine_relation_types_for_doc,
            load_local_graphstore,KGRetriever,KGRagRelationStrategy,evaluate_relations,RelationEvalAggregator)


def load_rows(path):
    rows=[]
    with Path(path).open(encoding='utf8') as src:
        for line in src:
            if not line.strip():continue
            d=json.loads(line)
            rows.append((f'{len(rows):05d}-{sha(d)[:16]}',d))
    return rows


def positive(doc):
    return isinstance(doc.get('relations'),dict) and any(
        isinstance(v,list) and any(isinstance(p,(list,tuple)) and len(p)==2 for p in v)
        for k,v in doc['relations'].items() if k!='null')


def choose_three_shots(rows, shots_type):
    """Use the same 3-row, greedy label-coverage policy as OntoRAG runners.

    Same ordering and pool preference; three ROWS are guaranteed.
    Source documents may share document_id (known FinCausal characteristic).
    """
    candidates=[(rid,doc) for rid,doc in rows if positive(doc)]
    pool=[(rid,d) for rid,d in candidates if d.get('type')==shots_type]
    if len(pool)<3:pool=candidates
    if len(pool)<3:raise RuntimeError('Need three positive labeled rows from '+shots_type)
    selected=[];covered=set()
    while len(selected)<3:
        options=[(i,item) for i,item in enumerate(pool) if item[0] not in {x[0] for x in selected}]
        def score(option):
            i,(rid,d)=option
            rels=d.get('relations') or {}
            names={k for k,v in rels.items() if k!='null' and isinstance(v,list) and v}
            return (len(names-covered),-i)
        winner=max(options,key=score)[1]
        selected.append(winner)
        rels=winner[1].get('relations') or {}
        covered.update(k for k,v in rels.items() if k!='null' and isinstance(v,list) and v)
    return selected


def _historical_kg_rebuild(dataset_path, kg_type):
    """Exact original builder functions + original graph store, in-memory only.

    Matches `tests/processing/kg.ipynb`, using exact per-dataset
    `--doc-types` with `--skip 0`, no limit.
    """
    import importlib.util
    src = ARCHIVE_ROOT / 'scripts/build_kg_from_preprocessed.py'
    spec = importlib.util.spec_from_file_location('kbs_original_fincausal_kg_builder',src)
    original_builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original_builder)
    from ragtree.kg.local_graphstore import LocalGraphStore
    graph = LocalGraphStore()
    n_docs = n_triples = 0
    source_ids = set()
    for doc in original_builder._iter_docs(dataset_path,doc_types=[kg_type],skip=0,limit=None):
        n_docs += 1
        source_ids.add(str(doc.get('document_id') or doc.get('id') or ''))
        entities = doc.get('entities') or {}
        if isinstance(entities,dict):
            for eid, ent in entities.items():
                if isinstance(eid,str) and isinstance(ent,dict):
                    graph.upsert_node(eid,{'type':ent.get('type'),'mentions':ent.get('mentions',[])})
        for h, r, t, meta in original_builder._extract_triples_from_doc(doc):
            graph.add_edge(h,r,t,meta)
            n_triples += 1
    if not n_docs:
        raise RuntimeError('STOP: original KG builder selected no documents of type '+kg_type)
    stats=dict(num_docs=n_docs,num_triples=n_triples,num_nodes=len(graph._nodes),num_edges=len(graph._edges))
    return graph, stats, source_ids


def build_historical_kg_from_archived_source(repo, dataset_path, out_path, dataset, kg_type):
    """Build only if missing; no modification of any existing KG."""
    if out_path.exists():
        print('Historical KG already exists; no rebuilding:',out_path,flush=True)
        return
    graph,stats,_=_historical_kg_rebuild(dataset_path, kg_type)
    payload=dict(dataset_key=dataset, source_path='data/preprocessed/'+dataset+'.jsonl',
                 params={'doc_types':kg_type,'skip':0,'limit':None},
                 stats=stats,graph=graph.to_dict())
    out_path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(out_path,payload)
    print('[original KG builder] wrote:',out_path,flush=True)
    print('[original KG builder] stats:',stats,flush=True)
    print('WARNING: KG contains GOLD relations from original '+kg_type+' split; overlap checked.',flush=True)


def verify_historical_kg_exact(dataset_path, kg_payload, kg_type):
    """Verify every original KG node, attribute, edge, metadata, adjacency.

    Regenerate in memory; existing KG is never overwritten. Return KG source IDs.
    """
    graph,stats,source_ids=_historical_kg_rebuild(dataset_path, kg_type)
    if kg_payload.get('stats') != stats:
        raise RuntimeError('STOP: KG stats differ from exact original '+kg_type+' builder: '
                           + str({'stored':kg_payload.get('stats'),'expected':stats}))
    if kg_payload.get('graph') != graph.to_dict():
        raise RuntimeError('STOP: KG content differs from original gold builder ('+kg_type+') '
                           '(nodes, attributes, edges, metadata or adjacency). No API calls.')
    print('HISTORICAL KG CONTENT: PASS; verified against original builder: '
          f"{stats['num_docs']} {kg_type} docs, {stats['num_triples']} gold edges, "
          f"{stats['num_nodes']} nodes",flush=True)
    return source_ids


class EchoClient:
    answer_text = ''
    def chat(self, messages):
        return self.answer_text


def make_strategy(Strategy, llm_cfg, retriever, config):
    class ArchivedWithEcho(Strategy):
        def _init_llm_client(self):
            return EchoClient()
    return ArchivedWithEcho(llm_cfg,retriever=retriever,
                            max_sentences_in_prompt=(config.get('kg_rag',{}) or {}).get('max_sentences_in_prompt'))


def cleaned_gold(relations, allowed):
    obj={}
    for label in allowed:
        value=(relations or {}).get(label,[])
        obj[label]=[[str(x[0]),str(x[1])] for x in value if isinstance(x,(list,tuple)) and len(x)==2 and all(isinstance(v,str) for v in x)] if isinstance(value,list) else []
    return obj


def three_shot_messages(strategy, determine_reltypes, shots, doc, allowed):
    """The original message builder is used UNMODIFIED for each demonstration
    and the target. Three assistant gold answers are the only new prompt content.
    """
    result=[{'role':'system','content':strategy.llm_config.system_prompt}]
    for _,s in shots:
        relations=determine_reltypes(s,None)
        frag=strategy.retriever.retrieve(s,rel_types=relations)
        msgs=strategy._build_messages(s,relations,frag)
        if len(msgs)!=2 or msgs[0]['role']!='system' or msgs[1]['role']!='user':
            raise RuntimeError('Archived original BYOKG message format changed unexpectedly')
        result.append(msgs[1]);result.append({'role':'assistant','content':json.dumps(cleaned_gold(s.get('relations'),relations),ensure_ascii=False)})
    frag=strategy.retriever.retrieve(doc,rel_types=allowed)
    msgs=strategy._build_messages(doc,allowed,frag)
    if len(msgs)!=2:raise RuntimeError('Original message format changed unexpectedly')
    result.append(msgs[1])
    assert len(result)==8 and sum(m['role']=='assistant' for m in result)==3
    return result,frag


def original_predict_from_text(strategy, doc, allowed, txt):
    """Execute the untouched original prediction and parsing code, no second API call."""
    strategy.llm_client.answer_text = txt
    return strategy.predict_relations(copy.deepcopy(doc),relation_types=allowed)


class OpenRouter:
    def __init__(self, key,args):
        self.key,self.args=key,args

    def _send(self,body):
        for attempt in range(self.args.retries+1):
            req=request.Request(API,data=canonical(body).encode('utf8'),method='POST',headers={
                'Authorization':'Bearer '+self.key,
                'Content-Type':'application/json',
                'X-Title':'RAGTree BYOKG original three-shot research',
            })
            try:
                with request.urlopen(req,timeout=self.args.timeout) as resp:
                    return json.load(resp)
            except error.HTTPError as e:
                detail=e.read(1500).decode('utf8',errors='replace')
                if e.code in (408,429,500,502,503,504) and attempt<self.args.retries:
                    time.sleep(min(30,2**(attempt+1)));continue
                raise RuntimeError(f'OpenRouter HTTP {e.code}: {detail}') from e
            except (OSError,TimeoutError) as e:
                if attempt<self.args.retries:
                    time.sleep(min(30,2**(attempt+1)));continue
                raise RuntimeError(f'OpenRouter network error: {e}') from e
        raise RuntimeError('Unreachable API retry state')

    def chat(self,messages):
        body={'model':MODEL,'messages':messages}
        if self.args.max_tokens is not None:body['max_tokens']=self.args.max_tokens
        if self.args.temperature is not None:body['temperature']=self.args.temperature
        if self.args.reasoning_effort is not None:body['reasoning_effort']=self.args.reasoning_effort
        if self.args.route=='preferred':body['provider']={'order':['coreweave','deepinfra'],'allow_fallbacks':True}
        elif self.args.route in ('coreweave','deepinfra'):
            body['provider']={'only':[self.args.route],'allow_fallbacks':False}
        response=self._send(body)
        choice=(response.get('choices') or [{}])[0]
        msg=choice.get('message') or {}
        answer=msg.get('content')
        if isinstance(answer,list):answer='\n'.join(str(x.get('text','')) for x in answer if isinstance(x,dict))
        if not isinstance(answer,str):answer=''
        return answer,choice.get('finish_reason'),response.get('usage'),response,body


def evaluate(a, path, out, population, shots, forbidden, evaluate_relations, Aggregator, kg_source_ids):
    prediction_path=out/'predictions.jsonl'
    tmp=out/'predictions.jsonl.tmp'
    forbidden_rids={rid for rid,doc in population if str(doc.get('document_id') or doc.get('id') or '') in forbidden}
    with tmp.open('w',encoding='utf8') as stream:
        for rid,doc in population:
            rec=read_json(out/'records'/(rid+'.json'))
            entry=dict(doc)
            entry['pred_relations']=rec['pred_relations']
            stream.write(json.dumps(entry,ensure_ascii=False)+'\n')
    os.replace(tmp,prediction_path)
    official=evaluate_relations(gold_path=path,pred_path=prediction_path,doc_type_filter=a.doc_type_filter,ignore_labels=['null'])
    if official.get('counts',{}).get('num_docs_eval')!=len(population):
        raise RuntimeError('Official evaluator scored fewer records than expected')
    # Aggregate explicitly, verify identities and original source evaluator totals.
    full=Aggregator(ignore_labels={'null'}); clean=Aggregator(ignore_labels={'null'})
    excluded_demo=set()
    for rid,d in shots:
        excluded_demo.add(str(d.get('document_id') or d.get('id') or rid))
    for rid,doc in population:
        rec=read_json(out/'records'/(rid+'.json'))
        gold=doc['relations'];pred=rec['pred_relations']
        full.update(gold_relations=gold,pred_relations=pred)
        if str(doc.get('document_id') or doc.get('id') or '') not in forbidden:
            clean.update(gold_relations=gold,pred_relations=pred)
    if (official['counts']['tp'],official['counts']['fp'],official['counts']['fn']) != (full.total_tp,full.total_fp,full.total_fn):
        raise RuntimeError('Original evaluator disagrees with independent aggregator')
    def metrics(ag):
        n=ag.total_tp;fp=ag.total_fp;fn=ag.total_fn
        p=n/(n+fp) if n+fp else 0.0;r=n/(n+fn) if n+fn else 0.0
        return dict(tp=n,fp=fp,fn=fn,precision_percent=p*100,recall_percent=r*100,f1_percent=(2*p*r/(p+r)*100 if p+r else 0.0),num_docs_seen=ag.num_docs_seen)
    usage=Counter();empty=0;truncated=0
    for rid,_ in population:
        rec=read_json(out/'records'/(rid+'.json'))
        for key in ('prompt_tokens','completion_tokens','total_tokens','cost'):
            v=(rec.get('usage') or {}).get(key)
            if isinstance(v,(int,float)):usage[key]+=v
        empty+=not bool((rec.get('raw_answer') or '').strip());truncated+=(rec.get('finish_reason')=='length')
    safe = metrics(clean) if clean.num_docs_seen else None
    payload=dict(method='byokg_rag',dataset=DATASET,model=MODEL,sample=len(population),
        original_protocol=f'notebook KG from {DATASETS[DATASET]["kg_type"]} gold docs; evaluate {DATASETS[DATASET]["eval_type"]} ({DATASETS[DATASET]["expected_eval"]} docs); one hop, max 200 triples; original no demos',
        new_protocol='original retrieval and parsing plus 3 labeled examples; OpenRouter transport; notebook population',
        unsafe_evaluation_caveats=[
            'KG built from GOLD relation triples in notebook split; overlap with evaluated dataset may occur',
            'Per-document allowed relation schema is determined from GOLD relation keys',
            'Three labeled rows chosen by OntoRAG greedy coverage within the notebook demonstration split',
            '3-shot evaluation is NOT a byte-for-byte identical reproduction of the no-demo vLLM notebook',
            'Non-overlap subset is only diagnostic; shared graph nodes and features may cause other leakage',
            'If all evaluated docs contributed to KG, no leakage-excluded F1 can be estimated from this dataset'],
        official_original_evaluator=official,all=metrics(full),
        excluding_kg_source_and_demonstrations=safe,
        excluded_document_ids=sorted(forbidden),overlap_in_scored_population=len(forbidden_rids),
        kg_train_source_document_count=len(kg_source_ids),
        kg_source_overlap_in_scored_population=sum(
            str(d.get('document_id') or d.get('id') or '') in kg_source_ids for _,d in population),
        usage_observed=dict(usage),empty_answers=empty,truncated_answers=truncated,
        prediction_path=str(prediction_path))
    atomic_json(out/'comparison.json',payload)
    return payload



def dataset_kg_path(repo, ds):
    return repo / DATASETS[ds]['kg_rel']


def dataset_output_path(repo, args, ds):
    ds_info = DATASETS[ds]
    root = args.output_root if args.output_root.is_absolute() else repo / args.output_root
    return root / ds / f'preferred_original_{ds_info["eval_type"]}_{ds_info["expected_eval"]}'


def preflight_one(repo, cfg, a, ds):
    """Paid-call barrier: source population AND exact historical graph checked."""
    spec = DATASETS[ds]
    path = repo / cfg['datasets']['preprocessed'][ds]
    if not path.is_file():
        raise RuntimeError('STOP before API: missing original input: '+str(path))
    rows = load_rows(path)
    evaluated = [(rid,d) for rid,d in rows if spec['eval_type']=='all' or d.get('type')==spec['eval_type']]
    if len(evaluated)!=spec['expected_eval']:
        raise RuntimeError(f'STOP before API: {ds} notebook eval population mismatch: '
                           f'expected {spec["expected_eval"]} {spec["eval_type"]} rows, got {len(evaluated)}')
    kg_inputs = [(rid,d) for rid,d in rows if d.get('type')==spec['kg_type']]
    if not kg_inputs:
        raise RuntimeError(f'STOP before API: {ds} lacks KG source split {spec["kg_type"]}')
    shots = choose_three_shots(rows, spec['shots_type'])
    kg_path = dataset_kg_path(repo, ds)
    if a.build_original_kg:
        build_historical_kg_from_archived_source(repo, path, kg_path, ds, spec['kg_type'])
    if not kg_path.is_file():
        raise RuntimeError(f'STOP before API: historical {ds} KG is missing:\n  {kg_path}\n'
                           f'Build exactly using archived builder:\n  python -u {Path(__file__).name} '
                           f'--datasets {ds} --build-original-kg')
    payload=read_json(kg_path)
    params=payload.get('params') or {}
    if payload.get('dataset_key')!=ds or params != {'doc_types':spec['kg_type'],'skip':0,'limit':None}:
        raise RuntimeError(f'STOP before API: {ds} historical KG metadata mismatch: '+str(params))
    kg_ids=verify_historical_kg_exact(path,payload,spec['kg_type'])
    shot_ids={str(d.get('document_id') or d.get('id') or rid) for rid,d in shots}
    overlap=sum(str(d.get('document_id') or d.get('id') or '') in kg_ids for rid,d in evaluated)
    print(f'  {ds}: evaluation={len(evaluated)}, KG_source={len(kg_inputs)} {spec["kg_type"]} docs, '
          f'KG scored overlap={overlap}, demonstrations={len(shots)}, '
          f'distinct demo IDs={len(shot_ids)}',flush=True)
    print('    demonstrations:',*[str(d.get('document_id') or d.get('id') or rid) for rid,d in shots],sep='\n      ',flush=True)
    return dict(dataset_sha=file_sha(path),kg_sha=file_sha(kg_path),shot_sha=[sha(d) for rid,d in shots],
                population_count=len(evaluated),kg_source_count=len(kg_inputs))


def run_dataset(repo, cfg, a, ds, verified, imports):
    """Run original archived strategy on one full notebook evaluation population."""
    global DATASET
    DATASET=ds
    spec=DATASETS[ds]
    (RunnerSections,build_llm,determine,load_store,Retriever,Strategy,evaluator,Aggregator)=imports
    path=repo/cfg['datasets']['preprocessed'][ds]
    kg_path=dataset_kg_path(repo,ds)
    if file_sha(path)!=verified['dataset_sha'] or file_sha(kg_path)!=verified['kg_sha']:
        raise RuntimeError('STOP: '+ds+' files changed since preflight. No inference.')
    rows=load_rows(path)
    source_population=[(rid,d) for rid,d in rows if spec['eval_type']=='all' or d.get('type')==spec['eval_type']]
    n=len(source_population) if a.sample=='all' else int(a.sample)
    if n>len(source_population):
        raise ValueError(f'{ds}: sample {n} exceeds original evaluation population {len(source_population)}')
    population=source_population[:n]
    shots=choose_three_shots(rows,spec['shots_type'])
    if [sha(d) for rid,d in shots]!=verified['shot_sha']:
        raise RuntimeError('STOP: demonstration selection changed since source preflight')
    llm=build_llm(cfg=cfg,sections=RunnerSections('kg_rag','kg_rag','kg_rag_docre'),
                  backend_override='vllm',model_override=MODEL)
    if not llm.system_prompt:raise RuntimeError('Missing original BYOKG system prompt')
    graph=load_store(kg_path)
    retriever=Retriever(graph,max_hops=1,max_triples=200,allowed_relations=None)
    # All KG sources, not only the first N documents being evaluated.
    kg_ids={str(d.get('document_id') or d.get('id') or '') for _,d in rows if d.get('type')==spec['kg_type']}
    shot_ids={str(d.get('document_id') or d.get('id') or rid) for rid,d in shots}
    forbidden=kg_ids|shot_ids
    overlap_kg=sum(str(d.get('document_id') or d.get('id') or '') in kg_ids for _,d in population)
    overlap_shots=sum(str(d.get('document_id') or d.get('id') or '') in shot_ids for _,d in population)
    print(f'\n[{ds}] Original notebook: KG source={spec["kg_type"]} (all rows, skip=0), '
          f'evaluation={spec["eval_type"]}: {len(population)}/{len(source_population)} docs',flush=True)
    print(f'  original KG: {kg_path}; source-overlap={overlap_kg}; '
          f'example-overlap={overlap_shots}; GOLD-derived allowed relation keys: YES',flush=True)
    print(f'  original KG retrieval: 1 hop, max 200 triples; '
          f'original generation overrides: NONE unless explicitly requested',flush=True)
    print(f'  explicit 3 examples: {len(shots)} rows, {len(shot_ids)} distinct IDs, '
          f'pool={spec["shots_type"]}',flush=True)
    sample_strategy=make_strategy(Strategy,llm,retriever,cfg)
    for rid,d in population[:3]:
        types=determine(d,None)
        messages,_=three_shot_messages(sample_strategy,determine,shots,d,types)
        if (len(messages)!=8 or sum(x['role']=='assistant' for x in messages)!=3
                or len([x for x in messages if x['role']=='user'])!=4):
            raise RuntimeError('STOP: original three-shot prompt contract failed')
    print('  original strategy KG prompt + 3 labeled examples: PASS',flush=True)
    config_identity=dict(model=MODEL,dataset=ds,doc_type_filter=spec['eval_type'],
        dataset_sha=verified['dataset_sha'],kg_sha=verified['kg_sha'],
        archive_manifest_sha=file_sha(ARCHIVE_ROOT/'SHA256_MANIFEST.json'),
        shot_rows=[sha(d) for _,d in shots],shot_document_ids=sorted(shot_ids),
        route=a.route,max_tokens=a.max_tokens,temperature=a.temperature,
        reasoning_effort=a.reasoning_effort,max_hops=1,max_triples=200,
        max_sentences=(cfg.get('kg_rag') or {}).get('max_sentences_in_prompt'))
    protocol_sha=sha(config_identity)
    out=dataset_output_path(repo,a,ds)
    records=out/'records'
    cached={};pending=[]
    for rid,doc in population:
        p=records/(rid+'.json')
        if p.is_file():
            record=read_json(p)
            if record.get('protocol_sha')!=protocol_sha or record.get('rid')!=rid or record.get('doc_sha')!=sha(doc):
                raise RuntimeError('STOP: incompatible saved checkpoint: '+str(p)+'; use a different output root')
            cached[rid]=record
        else:pending.append((rid,doc))
    print(f'  CHECKPOINT cached={len(cached)} pending={len(pending)} '
          f'workers={a.workers} batch={a.batch} at {out}',flush=True)
    if a.rescore_only and pending:
        raise RuntimeError('RESCORE-ONLY STOP: '+str(len(pending))+' predictions missing. Zero API calls.')
    if not a.execute and not a.rescore_only:
        print('  DRY RUN PASS. No API requests.',flush=True)
        return None
    if a.execute and pending and not a.rescore_only:
        key=os.environ.get('OPENROUTER_API_KEY','').strip()
        if not key:raise RuntimeError('OPENROUTER_API_KEY missing. source ~/.config/ragtree/openrouter.env')
        client=OpenRouter(key,a)
        records.mkdir(parents=True,exist_ok=True)
        def run_one(item):
            rid,doc=item
            st=make_strategy(Strategy,llm,retriever,cfg)
            types=determine(doc,None)
            messages,frag=three_shot_messages(st,determine,shots,doc,types)
            answer,finish,usage,raw,body=client.chat(messages)
            pred=original_predict_from_text(st,doc,types,answer)
            rec=dict(rid=rid,doc_sha=sha(doc),protocol_sha=protocol_sha,
                relation_types=types,pred_relations=pred,raw_answer=answer,
                finish_reason=finish,usage=usage,response=raw,
                messages_sha=sha(messages),messages=messages,
                kg_fragment=frag.to_dict(),request_generation={k:body.get(k) for k in ('max_tokens','temperature','reasoning_effort')},
                prompt_messages=len(messages))
            atomic_json(records/(rid+'.json'),rec)
            return rid,rec
        remaining=list(pending)
        first=remaining.pop(0)
        rid,rec=run_one(first)
        if not (rec['raw_answer'] or '').strip() or rec['finish_reason']=='length':
            raise RuntimeError('Paid precheck returned an empty/truncated answer; saved, stop before parallel wave')
        print('  paid single-document precheck saved:',rid,flush=True)
        wave=0
        while remaining:
            wave+=1
            tasks=remaining[:a.batch]
            remaining=remaining[a.batch:]
            errors=[];saved=0
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                fut={pool.submit(run_one,x):x[0] for x in tasks}
                for f in as_completed(fut):
                    try:f.result();saved+=1
                    except Exception as e:errors.append((fut[f],str(e)))
            print(f'  [{ds}] wave {wave}: saved {saved}/{len(tasks)}, errors={len(errors)}, pending={len(remaining)}',flush=True)
            if errors:raise RuntimeError('STOP (resume safe): '+str(errors[:5]))
    # evaluate() uses original official evaluator. Explicit doc filter is the notebook filter.
    a.doc_type_filter=spec['eval_type']
    out.mkdir(parents=True,exist_ok=True)
    result=evaluate(a,path,out,population,shots,forbidden,evaluator,Aggregator,kg_ids)
    f1=result['all']['f1_percent']
    print(f'\n=== FINISHED BYOKG-RAG / {ds}: {len(population)}/{len(source_population)}; MICRO-F1 = {f1:.4f}% ===',flush=True)
    print(' TP={tp} FP={fp} FN={fn}'.format(**result['all']),flush=True)
    clean=result['excluding_kg_source_and_demonstrations']
    if clean is None:
        print(' F1 excluding KG-source and demonstration documents: N/A (no independent docs)',flush=True)
    else:
        print(' F1 excluding KG-source and demonstration documents: %.4f%% (%d docs)'%(clean['f1_percent'],clean['num_docs_seen']),flush=True)
    print(f' KG-source overlap: {overlap_kg} documents; 3-shot overlap: {overlap_shots}',flush=True)
    print(' Historical notebook used NO demonstrations; three-shot protocol differs.',flush=True)
    print(' REPORT:',out/'comparison.json',flush=True)
    return dict(dataset=ds,n_docs=len(population),total=len(source_population),
                f1_percent=f1,counts={k:result['all'][k] for k in ('tp','fp','fn')},
                excluded_f1_percent=clean['f1_percent'] if clean else None,
                excluded_docs=clean['num_docs_seen'] if clean else 0,
                report=str(out/'comparison.json'))


def main():
    p=argparse.ArgumentParser(description='(*) Archived original BYOKG-RAG + explicit 3 examples, 3 remaining datasets')
    p.add_argument('--config',type=Path,default=ARCHIVE_ROOT/'configs/default.yaml')
    p.add_argument('--datasets',choices=['all',*DATASETS],default='all')
    p.add_argument('--sample',default='20',help='N first notebook-scored docs per dataset, or all')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--route',choices=['preferred','coreweave','deepinfra','auto'],default='preferred')
    p.add_argument('--max-tokens',type=int,default=None,help='Optional NON-historical generation override')
    p.add_argument('--temperature',type=float,default=None,help='Optional NON-historical generation override')
    p.add_argument('--reasoning-effort',choices=['low','medium','high'],default=None)
    p.add_argument('--timeout',type=int,default=180)
    p.add_argument('--retries',type=int,default=3)
    p.add_argument('--output-root',type=Path,default=Path('results/kbs_provider_ab/original_byokg_three_shots'))
    p.add_argument('--rescore-only',action='store_true',help='Require all checkpoints; strictly no network')
    p.add_argument('--build-original-kg',action='store_true',help='Build missing exact historical KGs, no inference')
    p.add_argument('--execute',action='store_true',help='Enable paid OpenRouter requests')
    a=p.parse_args()
    if a.build_original_kg and a.execute:
        raise RuntimeError('Build and inference are separate steps. Omit --execute with --build-original-kg')
    if a.rescore_only and a.execute:
        raise RuntimeError('--rescore-only must not be combined with --execute')
    if a.sample!='all':
        if not a.sample.isdecimal() or int(a.sample)<1:raise ValueError('--sample must be a positive integer or all')
    if not 1<=a.workers<=64 or not 1<=a.batch<=256:raise ValueError('workers 1..64 and batch 1..256')
    repo=Path.cwd().resolve()
    if not (repo/'ragtree').is_dir():raise RuntimeError('Launch from RAGTree repository root')
    if not a.config.is_file():raise RuntimeError('Missing original YAML: '+str(a.config))
    manifest=read_json(ARCHIVE_ROOT/'SHA256_MANIFEST.json')
    if file_sha(a.config)!=manifest['files']['configs/default.yaml']:
        raise RuntimeError('STOP: config does not match archived original default.yaml')
    imports=isolated_original_imports(repo)
    import yaml
    cfg=yaml.safe_load(a.config.read_text(encoding='utf8'))
    selected=list(DATASETS) if a.datasets=='all' else [a.datasets]
    print('(*) ORIGINAL BYOKG-RAG + EXPLICIT 3 SHOTS; GPT-OSS-20B / OpenRouter',flush=True)
    print('DATASET ORDER:', ' -> '.join(f'{ds} ({DATASETS[ds]["expected_eval"]})' for ds in selected),flush=True)
    print('NOTE: archival BYOKG-RAG used 0 examples; 3 examples are the requested experimental extension.',flush=True)
    print('PREFLIGHT ALL datasets + historical gold-KGs BEFORE any paid calls:',flush=True)
    verified={}
    for ds in selected:
        verified[ds]=preflight_one(repo,cfg,a,ds)
    print('PREFLIGHT ALL PASS; none of the installed RAGTree files was modified.',flush=True)
    completed=[]
    for ds in selected:
        result=run_dataset(repo,cfg,a,ds,verified[ds],imports)
        if result is not None:
            completed.append(result)
            # Each score is printed and saved before the next dataset begins.
            summary_name='summary_all_completed.json' if a.sample=='all' else f'summary_sample_{a.sample}_completed.json'
            summary_root=a.output_root if a.output_root.is_absolute() else repo/a.output_root
            atomic_json(summary_root/summary_name,dict(model=MODEL,method='byokg_rag',
                protocol='original KG-RAG algorithm + three explicit examples; original gold KG and parser',
                selected_datasets=selected,completed=completed))
            print('  updated cumulative summary:',summary_root/summary_name,flush=True)
    if completed:
        print('\nALL REQUESTED DATASETS COMPLETED:',len(completed),'/',len(selected),flush=True)
        for r in completed:
            print(f'  {r["dataset"]}: F1={r["f1_percent"]:.4f}%, '
                  f'excluding KG-source/demos={r["excluded_f1_percent"] if r["excluded_f1_percent"] is not None else "N/A"}',flush=True)
    elif not a.execute and not a.rescore_only:
        print('\nDRY RUN COMPLETE: all exact sources + KGs verified; no API requests.',flush=True)

if __name__=='__main__':
    main()
