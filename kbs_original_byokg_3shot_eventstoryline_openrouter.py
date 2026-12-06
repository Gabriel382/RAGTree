#!/usr/bin/env python3
"""(*) BYOKG-RAG original source, explicit 3-shot extension, OpenRouter, parallel, resume.

The archived original KGRagRelationStrategy and KGRetriever are imported directly
from the verified source snapshot bundled in ``kbs_byokg_original/``. Their
retrieval, prompt building, parsing, normalization and official evaluation remain
unchanged. Only a three-demonstration chat prefix and transport/checkpointing are
added. NO requests unless --execute. All checkpoints are isolated.

IMPORTANT RESEARCH LIMITATION: the historical EventStoryLine KG was built from
GOLD relations in the first ten 'full' documents, so KG-context leakage may occur.
Original per-document allowed labels also come from gold relations. These are
retained for notebook fidelity, and disclosed in the report. A score excluding
three demo docs and ten KG-source docs is reported as a diagnostic.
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
DEFAULT_RESULTS = 'results/kbs_provider_ab/original_byokg_three_shots/eventstoryline/preferred_original_full_254'
DATASET = 'eventstoryline'
TOTAL_DOCS_EXPECTED = 443
FULL_DOCS_EXPECTED = 254
DEFAULT_ALL_RESULTS = 'results/kbs_provider_ab/original_byokg_three_shots/eventstoryline/preferred_original_all_443_extension'
KG_REL = 'data/kg/eventstoryline__types=full_skip=0_limit=10__kg.json'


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


def choose_three_shots(rows):
    """Same deterministic three-row/label-coverage selection as ontology runner.
    Require THREE DISTINCT document IDs, to avoid FinCausal-like duplicate docs.
    """
    candidates=[(rid,doc) for rid,doc in rows if positive(doc)]
    split_group=[pair for pair in candidates if pair[1].get('type')=='train']
    pool = split_group if len({str(d.get('document_id') or d.get('id') or rid) for rid,d in split_group})>=3 else candidates
    chosen=[]; covered=set(); used=set()
    while len(chosen)<3:
        options=[]
        for pos,(rid,d) in enumerate(pool):
            did=str(d.get('document_id') or d.get('id') or rid)
            if did in used:continue
            rels=d.get('relations') or {}
            names={k for k,v in rels.items() if k!='null' and isinstance(v,list) and v}
            options.append((len(names-covered),-pos,rid,d,did,names))
        if not options:raise RuntimeError('Need three distinct labeled demonstration documents')
        _,_,rid,d,did,names=max(options,key=lambda a:(a[0],a[1]))
        chosen.append((rid,d));used.add(did);covered.update(names)
    return chosen



def build_historical_kg_from_archived_source(repo, input_path, out_path):
    """Explicitly rebuild the exact historical `full`, first-10 GOLD KG.

    Call the unmodified original builder's `_iter_docs` and
    `_extract_triples_from_doc` in-process. Use the original graph store and
    output structure from its original main(); never use a reimplementation
    of retrieval, and never overwrite a pre-existing graph artifact.
    """
    if out_path.exists():
        print('Historical KG already exists; no rebuilding:',out_path,flush=True)
        return
    import importlib.util
    builder_src = ARCHIVE_ROOT/'scripts/build_kg_from_preprocessed.py'
    spec=importlib.util.spec_from_file_location('kbs_archived_original_kg_builder',builder_src)
    builder=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    from ragtree.kg.local_graphstore import LocalGraphStore
    gs=LocalGraphStore()
    num_docs=num_triples=0
    for doc in builder._iter_docs(input_path,doc_types=['full'],skip=0,limit=10):
        num_docs+=1
        ents=doc.get('entities') or {}
        if isinstance(ents,dict):
            for eid,entity in ents.items():
                if isinstance(eid,str):
                    gs.upsert_node(eid,{'type':entity.get('type'),'mentions':entity.get('mentions',[])})
        triples=builder._extract_triples_from_doc(doc)
        for head,relation,tail,meta in triples:
            gs.add_edge(head,relation,tail,meta)
            num_triples+=1
    if num_docs!=10:
        raise RuntimeError('Historical builder found '+str(num_docs)+' full docs, expected 10')
    payload=dict(dataset_key=DATASET,
                 source_path='data/preprocessed/eventstoryline.jsonl',
                 params={'doc_types':'full','skip':0,'limit':10},
                 stats={'num_docs':num_docs,'num_triples':num_triples,
                        'num_nodes':len(gs._nodes),'num_edges':len(gs._edges)},
                 graph=gs.to_dict())
    out_path.parent.mkdir(parents=True,exist_ok=True)
    out_path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    print('[original KG builder] wrote:',out_path,flush=True)
    print('[original KG builder] stats:',payload['stats'],flush=True)
    print('NOTE: KG includes GOLD relations from the first 10 full documents. This may leak evaluation labels.',flush=True)



def verify_historical_kg_exact(dataset_path, kg_payload):
    """Rebuild in memory using archived ORIGINAL builder & LocalGraphStore.

    Check the complete stored graph: entities/attributes, edges/metadata, adjacency,
    and summary counts. No filesystem writes or inference calls.
    """
    import importlib.util
    src=ARCHIVE_ROOT/'scripts/build_kg_from_preprocessed.py'
    spec=importlib.util.spec_from_file_location('kbs_original_kg_validation',src)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from ragtree.kg.local_graphstore import LocalGraphStore
    gs=LocalGraphStore()
    n_docs=n_triples=0
    for doc in module._iter_docs(dataset_path,doc_types=['full'],skip=0,limit=10):
        n_docs+=1
        ents=doc.get('entities') or {}
        if isinstance(ents,dict):
            for eid,ent in ents.items():
                if isinstance(eid,str):
                    gs.upsert_node(eid,{'type':ent.get('type'),'mentions':ent.get('mentions',[])})
        for head,rel,tail,meta in module._extract_triples_from_doc(doc):
            gs.add_edge(head,rel,tail,meta)
            n_triples+=1
    if n_docs!=10:
        raise RuntimeError('STOP: original KG builder did not find 10 full documents')
    expected_stats=dict(num_docs=n_docs,num_triples=n_triples,
                        num_nodes=len(gs._nodes),num_edges=len(gs._edges))
    if kg_payload.get('stats')!=expected_stats:
        raise RuntimeError('STOP: existing KG stats differ from original first-10-full builder: '+
                           str({'stored':kg_payload.get('stats'),'expected':expected_stats}))
    if kg_payload.get('graph')!=gs.to_dict():
        raise RuntimeError('STOP: existing KG graph does not match EXACT original builder result '
                           '(nodes, attributes, edges, metadata and adjacency). No API calls.')
    print('HISTORICAL KG CONTENT: PASS; exact original builder result matched: '
          '10 full docs, '+str(n_triples)+' gold edges, '+str(len(gs._nodes))+' nodes',flush=True)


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


def evaluate(a, path, out, population, shots, forbidden, evaluate_relations, Aggregator):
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
    payload=dict(method='byokg_rag',dataset=DATASET,model=MODEL,sample=len(population),
        original_protocol='notebook local KG from first 10 full docs; evaluate full type only; one hop, 200 max triples; default no demos',
        new_protocol=('original retrieval and parsing plus 3 explicit labeled few-shot chat examples; OpenRouter transport; evaluation type='+a.doc_type_filter),
        unsafe_evaluation_caveats=['KG built from GOLD relation triples of first 10 full-type source docs (possibly evaluated)',
            'Per-document allowed relation schema is determined from GOLD relation keys',
            'Three demonstrations selected from evaluation population; overlap reported',
            '3-shot evaluation is not byte-for-byte identical to historical no-demo notebook',
            'Excluding KG-source documents is only a diagnostic: shared graph nodes can still leak other information'],
        official_original_evaluator=official,all=metrics(full),
        excluding_kg_source_and_demonstrations=metrics(clean),
        excluded_document_ids=sorted(forbidden),overlap_in_scored_population=len(forbidden_rids),
        usage_observed=dict(usage),empty_answers=empty,truncated_answers=truncated,
        prediction_path=str(prediction_path))
    atomic_json(out/'comparison.json',payload)
    return payload


def main():
    p=argparse.ArgumentParser(description='(*) Original BYOKG-RAG + 3 demonstrations, EventStoryLine; parallel OpenRouter with resume')
    p.add_argument('--config',type=Path,default=ARCHIVE_ROOT/'configs/default.yaml')
    p.add_argument('--kg-path',type=Path,default=Path(KG_REL))
    p.add_argument('--sample',default='20',help='20 for small test; all for 254 original full docs (or 443 with --doc-type-filter all)')
    p.add_argument('--doc-type-filter',choices=['full','all'],default='full',help='full=original notebook (254); all=443-document extension, NOT historical')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--route',choices=['preferred','coreweave','deepinfra','auto'],default='preferred')
    p.add_argument('--max-tokens',type=int,default=None,help='Optional generation change; original forwarded none')
    p.add_argument('--temperature',type=float,default=None,help='Optional generation change; original forwarded none')
    p.add_argument('--reasoning-effort',choices=['low','medium','high'],default=None)
    p.add_argument('--timeout',type=int,default=180)
    p.add_argument('--retries',type=int,default=3)
    p.add_argument('--output-root',type=Path,default=None,help='Default isolates full=254 from all=443 outputs')
    p.add_argument('--rescore-only',action='store_true',help='Only rescore existing complete checkpoints; never infer')
    p.add_argument('--build-original-kg',action='store_true',help='Explicitly build historical KG using source-verified original builder; no inference')
    p.add_argument('--execute',action='store_true',help='Actually call paid OpenRouter (not used in dry-run)')
    a=p.parse_args()
    if a.build_original_kg and a.execute:
        raise RuntimeError('--build-original-kg must be a separate unpaid step; omit --execute')
    repo=Path.cwd().resolve()
    if not (repo/'ragtree').is_dir():raise RuntimeError('Run from root of installed ragtree repository')
    if not 1<=a.workers<=64 or not 1<=a.batch<=256:raise ValueError('workers 1..64, batch 1..256')
    if a.sample!='all':
        try:n=int(a.sample)
        except ValueError:raise ValueError('--sample should be an integer or all')
        if n<1:raise ValueError('--sample should be positive')
    else:n=None
    if a.output_root is None:
        a.output_root=Path(DEFAULT_RESULTS if a.doc_type_filter=='full' else DEFAULT_ALL_RESULTS)
    if not a.config.is_file():raise RuntimeError('Original YAML missing: '+str(a.config))
    if file_sha(a.config) != read_json(ARCHIVE_ROOT/'SHA256_MANIFEST.json')['files']['configs/default.yaml']:
        raise RuntimeError('STOP: supplied YAML is not the exact original archive')
    (RunnerSections,build_llm,determine,load_store,Retriever,Strategy,evaluator,Aggregator)=isolated_original_imports(repo)
    import yaml
    cfg=yaml.safe_load(a.config.read_text(encoding='utf8'))
    llm=build_llm(cfg=cfg,sections=RunnerSections('kg_rag','kg_rag','kg_rag_docre'),
                  backend_override='vllm',model_override=MODEL)
    if not llm.system_prompt:raise RuntimeError('Missing original BYOKG system prompt')
    dataset_path=repo/cfg['datasets']['preprocessed']['eventstoryline']
    if not dataset_path.is_file():raise RuntimeError('Missing EventStoryLine JSONL '+str(dataset_path))
    rows=load_rows(dataset_path)
    full_rows=[(rid,doc) for rid,doc in rows if doc.get('type')=='full']
    print('(*) ORIGINAL BYOKG-RAG + EXPLICIT 3 SHOTS / OpenRouter',flush=True)
    print(f'DATASET eventstoryline: all_rows={len(rows)} full_rows={len(full_rows)} '
          f'evaluation_filter={a.doc_type_filter}',flush=True)
    if len(rows)!=TOTAL_DOCS_EXPECTED or len(full_rows)!=FULL_DOCS_EXPECTED:
        raise RuntimeError('EventStoryLine source dataset population differs from verified server '
            f'(expected all={TOTAL_DOCS_EXPECTED}, full={FULL_DOCS_EXPECTED}). Stop before API.')
    source_population=full_rows if a.doc_type_filter=='full' else rows
    if n is None:n=len(source_population)
    if n>len(source_population):
        raise ValueError('Requested sample '+str(n)+' exceeds '+a.doc_type_filter+' population '+str(len(source_population)))
    population=source_population[:n]
    print('Historical notebook: --doc-type-filter full (254 docs); KG: first 10 full docs.',flush=True)
    if a.doc_type_filter=='all':
        print('PROTOCOL EXTENSION: evaluating 443 all-type docs, NOT the historical full-only population.',flush=True)
    print('Selected for evaluation:',len(population),'/',len(source_population),flush=True)
    shots=choose_three_shots(rows)
    print('Original system prompt chars:',len(llm.system_prompt),'original KG path:',a.kg_path,flush=True)
    print('Examples: 3 actual labelled documents, IDs:',*[d.get('document_id') or d.get('id') for _,d in shots],sep='\n  ',flush=True)
    kg_file=a.kg_path if a.kg_path.is_absolute() else repo/a.kg_path
    if a.build_original_kg:
        build_historical_kg_from_archived_source(repo,dataset_path,kg_file)
    if not kg_file.is_file():
        raise RuntimeError('MISSING historical EventStoryLine KG. Build it using the UNMODIFIED original command:\n'
           '  python kbs_original_byokg_3shot_eventstoryline_openrouter.py --build-original-kg '
           '\nThen rerun preflight. WARNING: this uses 10 gold-labelled documents and can leak to evaluation.')
    payload=read_json(kg_file)
    kg_params=payload.get('params') or {}
    if payload.get('dataset_key')!='eventstoryline' or kg_params.get('doc_types')!='full' or kg_params.get('skip')!=0 or kg_params.get('limit')!=10:
        raise RuntimeError('Historical KG metadata mismatch; expected dataset=eventstoryline, type=full, skip=0, limit=10')
    if (payload.get('stats') or {}).get('num_docs')!=10:
        raise RuntimeError('Historical KG must have exactly 10 build documents')
    verify_historical_kg_exact(dataset_path,payload)
    graph=load_store(kg_file)
    retriever=Retriever(graph,max_hops=1,max_triples=200,allowed_relations=None)
    selected_source=[d for _,d in rows if d.get('type')=='full'][:10]
    kg_ids={str(d.get('document_id') or d.get('id') or '') for d in selected_source}
    shot_ids={str(d.get('document_id') or d.get('id') or '') for _,d in shots}
    forbidden=kg_ids|shot_ids
    overlap_kg=sum(str(d.get('document_id') or d.get('id') or '') in kg_ids for _,d in population)
    overlap_shots=sum(str(d.get('document_id') or d.get('id') or '') in shot_ids for _,d in population)
    print('KG original stats:',payload.get('stats'),'KG-source overlap in selected:',overlap_kg,flush=True)
    print('3-shot overlap in selected:',overlap_shots,'gold-derived per-doc relation-label schemas: YES',flush=True)
    print('Generation overrides (original NONE):',{'max_tokens':a.max_tokens,'temperature':a.temperature,'reasoning_effort':a.reasoning_effort},flush=True)
    if a.rescore_only and not a.execute:print('RESCORE ONLY, no inference.',flush=True)
    # Compute all messages before sending paid requests: retrieval and prompt parity checked.
    sample_strategy=make_strategy(Strategy,llm,retriever,cfg)
    for rid,d in population[:min(len(population),3)]:
        types=determine(d,None)
        messages,_=three_shot_messages(sample_strategy,determine,shots,d,types)
        if len(messages)!=8 or messages[0]['role']!='system':raise RuntimeError('Three-shot prompt contract failed')
    print('3-shot prompt parity: PASS; original KG retrieval, original user format, 3 separate examples',flush=True)
    kg_digest=file_sha(kg_file)
    config_identity=dict(model=MODEL,dataset=DATASET,doc_type_filter=a.doc_type_filter,dataset_sha=file_sha(dataset_path),kg_sha=kg_digest,
        archive_manifest_sha=file_sha(ARCHIVE_ROOT/'SHA256_MANIFEST.json'),
        shot_rows=[sha(d) for _,d in shots],shot_document_ids=sorted(shot_ids),
        route=a.route,max_tokens=a.max_tokens,temperature=a.temperature,reasoning_effort=a.reasoning_effort,
        max_hops=1,max_triples=200,max_sentences=(cfg.get('kg_rag') or {}).get('max_sentences_in_prompt'))
    protocol_sha=sha(config_identity)
    out=(a.output_root if a.output_root.is_absolute() else repo/a.output_root)
    records=out/'records'
    cached={}
    pending=[]
    for rid,doc in population:
        r=records/(rid+'.json')
        if r.is_file():
            obj=read_json(r)
            if obj.get('protocol_sha')!=protocol_sha or obj.get('rid')!=rid or obj.get('doc_sha')!=sha(doc):
                raise RuntimeError(f'INCOMPATIBLE CHECKPOINT: {r}. Never mix settings; choose separate --output-root.')
            cached[rid]=obj
        else:pending.append((rid,doc))
    print(f'CHECKPOINT cached={len(cached)} pending={len(pending)} sample={len(population)} workers={a.workers} batch={a.batch}',flush=True)
    print('OUTPUT:',out,flush=True)
    if a.rescore_only and pending:
        raise RuntimeError('RESCORE-ONLY blocked: '+str(len(pending))+' missing saved predictions; zero API calls made.')
    if not a.execute and not a.rescore_only:
        print('DRY RUN PASS. No OpenRouter requests. Add --execute to run or --rescore-only to rescore.',flush=True)
        return
    if a.execute and pending and not a.rescore_only:
        key=os.environ.get('OPENROUTER_API_KEY','').strip()
        if not key:raise RuntimeError('OPENROUTER_API_KEY missing. source ~/.config/ragtree/openrouter.env')
        client=OpenRouter(key,a)
        records.mkdir(parents=True,exist_ok=True)
        # Worker creates an original strategy with thread-local echo, so no cross-talk.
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
        # One paid precheck, so source and API formatting failures do not lead to a large wave.
        first=remaining.pop(0)
        rid,rec=run_one(first)
        if not (rec['raw_answer'] or '').strip() or rec['finish_reason']=='length':
            raise RuntimeError('Single-document paid precheck returned empty/truncated output; saved for audit. STOPPED before parallel wave.')
        print('OpenRouter paid single-document precheck saved:',rid,flush=True)
        wave_num=0
        while remaining:
            wave_num+=1;wave=remaining[:a.batch];remaining=remaining[a.batch:]
            errors=[];saved=0
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                fut={pool.submit(run_one,x):x[0] for x in wave}
                for f in as_completed(fut):
                    try:f.result();saved+=1
                    except Exception as e:errors.append((fut[f],str(e)))
            print(f'WAVE {wave_num}: saved {saved}/{len(wave)} errors={len(errors)} pending={len(remaining)}',flush=True)
            if errors:raise RuntimeError('STOP (resume-safe) '+str(errors[:5]))
    if not records.is_dir():raise RuntimeError('No result records to evaluate')
    out.mkdir(parents=True,exist_ok=True)
    result=evaluate(a,dataset_path,out,population,shots,forbidden,evaluator,Aggregator)
    print(f"\n=== FINISHED EventStoryLine / BYOKG-RAG ({a.doc_type_filter}): {len(population)}/{len(source_population)}; MICRO-F1 = {result['all']['f1_percent']:.4f}% ===",flush=True)
    print(' TP={tp} FP={fp} FN={fn}'.format(**result['all']),flush=True)
    safe=result['excluding_kg_source_and_demonstrations']
    print(' F1 EXCLUDING KG gold-source and demonstration docs: %.4f%% (%d docs)'%(safe['f1_percent'],safe['num_docs_seen']),flush=True)
    print(' historical BYOKG-RAG EventStoryLine reported F1: 11.89%; original notebook uses --doc-type-filter full; current 3-shot/provider protocol differs',flush=True)
    print(' completed, report:',out/'comparison.json',flush=True)

if __name__=='__main__':main()
