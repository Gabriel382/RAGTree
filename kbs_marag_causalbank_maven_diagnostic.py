#!/usr/bin/env python3
"""Read-only historical/stage audit and a bounded, separately named MARAG diagnostic search.
Requires unchanged kbs_marag_dataset_specific_bounded.py and DocRED final runner/archive.
No original records/locks modified. No evaluation gold pairs used in new inference prompts,
except the inherited per-document allowed-label schema and exactly three labeled demonstrations.
"""
from __future__ import annotations
import argparse, copy, json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import kbs_marag_dataset_specific_bounded as prior
import kbs_marag_docred_tune_final as common

PARENT_SHA = 'e6c5918880254fb7b7c30916363870a6272f4dd359d5f5bc9de2599aaa6b5356'
DATASETS = ('causalbank','maven_ere')
ROOT = Path('results/kbs_provider_ab/marag_causalbank_maven_diagnostic_v2')
OLD_ROOT = Path('results/kbs_provider_ab/marag_bounded_dataset_tuning_v1')
OLD_ADAPTER = prior.make_adapter

def setting(caps, *, verifier=True, effort=None, compact=True, dense=False, kg='historical'):
    x=prior.setting(caps,effort=effort,verifier=verifier,kg='historical' if kg=='historical' else 'lexical')
    x.update(compact=compact,dense=dense,kg_variant=kg)
    return x

VARIANTS = {
 'causalbank': {
    'compact_16k_noverify': setting((16384,16384,8192),verifier=False),
    'dense_complete_shots': setting((16384,16384,8192),verifier=False,dense=True),
    'dense_training_idkg': setting((16384,16384,8192),verifier=False,dense=True,kg='lemma_id'),
    'dense_training_idkg_verify': setting((16384,16384,8192),dense=True,kg='lemma_id'),
 },
 'maven_ere': {
    'compact_16_8_4': setting((16384,8192,4096)),
    'compact_32_16_8': setting((32768,16384,8192)),
    'compact_low_16_8_4': setting((16384,8192,4096),effort='low'),
    'compact_lexical_16_8_4': setting((16384,8192,4096),kg='lexical'),
 },
}

def pairset(obj):
    return {(r,h,t) for r, pairs in (obj.items() if isinstance(obj,dict) else []) if r!='null' and isinstance(pairs,list) for p in pairs if isinstance(p,(tuple,list)) and len(p)==2 and all(isinstance(z,str) for z in p) for h,t in [p]}

def count_summary(ag):
    m=ag.compute_metrics(); return {'n':ag.num_docs_seen,'tp':ag.total_tp,'fp':ag.total_fp,'fn':ag.total_fn,**{k:round(100*v,4) for k,v in m['micro'].items()},'per_relation':m['per_relation']}

def update(ag,d,p):ag.update(gold_relations=d['relations'],pred_relations=p or {})

def normalized(strategy,d,obj,labels,alias):
    if alias:obj,_=common.normalize_aliases(obj,labels)
    obj=obj if isinstance(obj,dict) else {}
    return strategy._normalize_relation_dict(strategy._normalize_pred_endpoints_to_entity_ids(copy.deepcopy(d),obj,labels),labels)

def audit(ctx,Strategy,Params,Aggregator):
    ds=ctx['ds']; strategy=object.__new__(Strategy);strategy.params=Params(keep_debug=False)
    pop=ctx['tune']; print('\nAUDIT',ds,'fixed tuning documents',len(pop),flush=True)
    print('GOLD density:',sum(len(pairset(d['relations'])) for _,d in pop),'relations;',sum(len(d.get('entities') or {}) for _,d in pop),'entity records')
    for name,setting0 in prior.CANDIDATES[ds].items():
        root=ctx['base']/name; path=root/'protocol.json'
        if not path.is_file():print(name,'missing protocol');continue
        ident=dict(ctx['ident'],variant=name,setting=setting0)
        if common.read(path)!=ident:raise RuntimeError('Old variant identity mismatch: '+name)
        stage={k:Aggregator(ignore_labels={'null'}) for k in ('base','gap','union','final')}; diag=Counter(); byrole=defaultdict(Counter)
        for i,d in pop:
            rp=root/'records'/(prior.rowid(i,d)+'.json')
            if not rp.is_file():raise RuntimeError('Missing tuning record: '+str(rp))
            rec=common.read(rp)
            if rec['row_hash']!=common.rid(d) or rec['protocol_sha']!=common.sha(ident) or rec['row_id']!=prior.rowid(i,d):raise RuntimeError('Old record mismatch')
            labels=strategy._infer_relation_types_from_doc(d); ents=set((d.get('entities') or {}).keys())
            parsed={}
            for call in rec['trace']:
                role=call['role']; raw=call.get('raw_answer',''); obj=strategy._extract_json_object(raw)
                q=byrole[role]; q['calls']+=1;q['parse_failed']+=not isinstance(obj,dict);q['truncated']+=call.get('finish_reason')=='length'
                pairs=pairset(obj); q['raw_pairs']+=len(pairs); q['unknown_label_pairs']+=sum(r not in labels for r,h,t in pairs);q['invalid_head_pairs']+=sum(h not in ents for r,h,t in pairs);q['invalid_tail_pairs']+=sum(t not in ents for r,h,t in pairs)
                normalized_obj=normalized(strategy,d,obj,labels,setting0['alias']); q['normalized_pairs']+=len(pairset(normalized_obj));parsed[role]=normalized_obj
            # Use saved pre-final merge (not an approximation) when present.
            debug=(rec.get('debug') or {}).get('marag',{})
            rawmerge=debug.get('merged_pred_raw')
            if isinstance(rawmerge,dict): union=normalized(strategy,d,rawmerge,labels,setting0['alias'])
            else: union=strategy._merge_prediction_dicts(labels,parsed.get('base',{}),parsed.get('gap',{}))
            for k,p in [('base',parsed.get('base',{})),('gap',parsed.get('gap',{})),('union',union),('final',rec['pred_relations'])]:update(stage[k],d,p)
            gs=pairset(d['relations']); us=pairset(union); fs=pairset(rec['pred_relations']);diag['union_gold_removed_by_final']+=len((us-fs)&gs);diag['union_false_removed_by_final']+=len((us-fs)-gs);diag['new_gold_in_final']+=len((fs-us)&gs);diag['new_false_in_final']+=len((fs-us)-gs)
        print(name,common.canon({k:{kk:vv for kk,vv in count_summary(v).items() if kk!='per_relation'} for k,v in stage.items()}),flush=True)
        print('  stage loss:',common.canon(dict(diag)),'raw:',common.canon({k:dict(v) for k,v in byrole.items()}),flush=True)
        print('  final per relation:',common.canon(count_summary(stage['final'])['per_relation']),flush=True)
    # Audit original predictions if the server still retains them, not later runs.
    candidates=[Path('data/processed')/f'{ds}.marag.vllm.jsonl']
    for p in candidates:
        if not p.is_file():print('HISTORICAL prediction file absent:',p);continue
        pp=common.rows(p); byid=defaultdict(list)
        for row in pp:byid[common.did(row)].append(row)
        ag=Aggregator(ignore_labels={'null'}); missing=ambiguous=0
        for i,d in pop:
            matches=byid.get(common.did(d),[])
            if not matches:missing+=1;continue
            if len(matches)!=1:ambiguous+=1;continue
            pred=matches[0].get('pred_relations')
            if not isinstance(pred,dict):missing+=1;continue
            update(ag,d,pred)
        print('HISTORICAL FILE (provenance not established):',p,'sha256',prior.filehash(p),'rows',len(pp),'matched tuning metrics',common.canon(count_summary(ag)),'missing',missing,'ambiguous',ambiguous,flush=True)
    mp=Path('results/relations')/ds/'marag.vllm.all.json'
    if mp.is_file():
        payload=common.read(mp);print('HISTORICAL METRICS FILE (provenance not established):',mp,common.canon({k:payload[k] for k in ('micro','counts','metrics') if k in payload})[:2000],flush=True)
    else:print('HISTORICAL metrics file absent:',mp,flush=True)
    for d in ctx['shots']:
        labels=strategy._infer_relation_types_from_doc(d); pairs=pairset(d.get('relations')); displayed=set(list((d.get('entities') or {}).keys())[:12]);orig_count=sum(min(6,len(v)) for k,v in d.get('relations',{}).items() if k!='null' and isinstance(v,list));print('SHOT',common.did(d),'gold pairs',len(pairs),'original max shown pairs',orig_count,'pairs outside first 12 entity IDs',sum(h not in displayed or t not in displayed for r,h,t in pairs),flush=True)

class ExactLemmaKG:
    """Only historical source graph edges. Do not query target gold relations.
    CausalBank converter derives stable entity IDs from lemmas. Keep both endpoints
    in the query, exclude every query document that is itself a graph source.
    """
    def __init__(self,lexical):
        self.edges=lexical.edges;self.source_ids=lexical.source_ids;self.incident=lexical.incident
    def retrieve(self,doc,limit=200):
        if common.did(doc) in self.source_ids:return []
        ids=set((doc.get('entities') or {}).keys()); indices=set()
        for eid in ids:indices.update(self.incident.get(eid,()))
        triples={(e['head'],str(e['rel']),e['tail']) for i in indices for e in [self.edges[i]] if e['head'] in ids and e['tail'] in ids and e['head']!=e['tail']}
        return [list(t) for t in sorted(triples)[:limit]]

def replace_tokens(text,mapping):
    if not mapping:return text
    pattern=r'(?<![A-Za-z0-9_])(?:'+'|'.join(re.escape(x) for x in sorted(mapping,key=len,reverse=True))+r')(?![A-Za-z0-9_])'
    return re.sub(pattern,lambda m:mapping[m.group()],text)

def make_adapter(Strategy,base,api_key):
    Parent=OLD_ADAPTER(Strategy,base,api_key)
    class Adapter(Parent):
        def predict_relations(self,doc,relation_types=None,*,few_shots=None):
            # Canonical IDs from input entities only, never from evaluation relations.
            ids=list((doc.get('entities') or {}).keys()); shot_ids=list(dict.fromkeys(eid for s in few_shots or [] for eid in (s.get('entities') or {})))
            self.compact_ids={eid:f'Q{i+1:04d}' for i,eid in enumerate(ids)}
            self.compact_ids.update({eid:f'S{i+1:04d}' for i,eid in enumerate(e for e in shot_ids if e not in self.compact_ids)})
            return super().predict_relations(doc,relation_types=relation_types,few_shots=few_shots)
        def _entities_block(self,doc):
            if not prior.SETTING['dense']:return super()._entities_block(doc)
            # CausalBank uses sentence_id/token_id and lemma; original formatter
            # reads sent_id/offset instead. Include observed lemma and positions.
            lines=[]
            for eid,e in (doc.get('entities') or {}).items():
                if not isinstance(e,dict):continue
                mentions=[f"{m.get('text') or m.get('trigger_word') or ''}@{m.get('sentence_id',m.get('sent_id'))}:{m.get('token_id',m.get('offset'))}" for m in e.get('mentions',[]) if isinstance(m,dict)]
                lines.append(f'{eid}\tLEMMA={e.get("lemma", "")}\tMENTIONS={"; ".join(mentions)}')
            return '\n'.join(lines) or '(no entities found)'
        def _few_shot_block(self,few_shots,allowed_relation_types):
            if not prior.SETTING['dense']:return super()._few_shot_block(few_shots,allowed_relation_types)
            # Exactly the existing three demonstration rows. No target annotations.
            blocks=[]
            for i,s in enumerate(few_shots,1):
                gold={r:(s.get('relations') or {}).get(r,[]) for r in allowed_relation_types}
                blocks.append(f'### Example {i}\nText:\n{self._doc_text_block(s)}\nEntities:\n{self._entities_block(s)}\nGold output JSON:\n'+json.dumps(gold,ensure_ascii=False))
            return '\n\n'.join(blocks)
        def _call_llm(self,messages):
            messages=copy.deepcopy(messages)
            if prior.SETTING['dense']:
                role=['base','gap','verifier'][len(self.trace)]
                task={'base':'Systematically consider every distinct ordered pair of listed lemmas and output all supported associations under the supplied label.', 'gap':'Systematically consider distinct ordered pairs not already in the current predictions; return only supported additional pairs.', 'verifier':'Keep plausible lexical associations; remove only clearly unsupported candidate pairs.'}[role]
                messages[1]['content'] += ('\n\nDataset task: the causal annotations are directed lexical-lemma pair associations among the listed entities, not only a single explicit clause-to-clause causal statement. '+task+' Do not infer a relation merely because two words co-occur. Training KG triples, when present, are evidence from other documents, not target annotations. Keep original JSON format.')
            if prior.SETTING['compact']:
                for msg in messages:msg['content']=replace_tokens(msg['content'],self.compact_ids)
                messages[1]['content']+='\nUse the Q-prefixed canonical IDs of the query document in every output pair. Do not use S-prefixed example-only IDs.'
            raw=super()._call_llm(messages)
            if prior.SETTING['compact']:
                raw=replace_tokens(raw,{v:k for k,v in self.compact_ids.items()});self.trace[-1]['decoded_answer']=raw;self.trace[-1]['id_encoding']='compact_v1'
            return raw
    return Adapter

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['audit','probe'],default='audit');p.add_argument('--datasets',default='all');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.stage=='audit' and a.execute:p.error('audit is read-only and never uses an API')
    if min(a.workers,a.batch)<1:p.error('positive workers/batch required')
    ds=list(DATASETS) if a.datasets=='all' else a.datasets.split(',')
    if not ds or any(x not in DATASETS for x in ds):p.error('choose causalbank,maven_ere')
    if prior.filehash(prior.__file__)!=PARENT_SHA:raise RuntimeError('Previous bounded runner SHA mismatch; use the supplied original file')
    repo=Path.cwd(); archive=common.verify(); lockhash=prior.verify_locked_config(repo)
    import yaml
    from ragtree.processing.rag.strategies.marag_relations import MARagRelationStrategy,MARAGParams,StateGraph
    from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    from ragtree.evaluation.relations.runner import evaluate_relations
    from ragtree.kg.local_graphstore import LocalGraphStore
    launcher=prior.load_module('diag_original_marag_launcher',common.ARCH/'scripts/run_marag_relations.py');builder=prior.load_module('diag_original_kg_builder',common.ARCH/'scripts/build_kg_from_preprocessed.py')
    cfg=yaml.safe_load((common.ARCH/'configs/default.yaml').read_text());llmc,_=launcher._build_llm_config(cfg,llm_section='marag',backend_override='openrouter',model_override=common.MODEL)
    contexts=[prior.prepare(repo,d,cfg,launcher,builder,LocalGraphStore,archive,lockhash) for d in ds]
    for c in contexts:
        if not (c['base']/'protocol.json').is_file():raise RuntimeError('Finish original bounded tuning first')
        if a.stage=='audit':audit(c,MARagRelationStrategy,MARAGParams,RelationEvalAggregator)
    if a.stage=='audit':return
    if StateGraph is None:raise RuntimeError('Install langgraph on server')
    key=os.environ.get('OPENROUTER_API_KEY');
    if a.execute and not key:raise RuntimeError('OPENROUTER_API_KEY missing')
    prior.make_adapter=make_adapter
    a.stage='tune' # run exactly the existing 40 rows, never full population
    def run(c):
        return prior.run(c,a,MARagRelationStrategy,MARAGParams,SubOntologyRetriever,RelationEvalAggregator,evaluate_relations,llmc,key)
    results={}
    for c0 in contexts:
        ds=c0['ds']; results[ds]={}; lex=c0['lexical'];c=dict(c0)
        c['base']=repo/ROOT/ds;c['ident']=dict(c0['ident'],diagnostic_runner=prior.filehash(__file__),parent_protocol_sha=common.sha(c0['ident']),diagnostic_candidates=VARIANTS[ds])
        if (c['base']/'protocol.json').is_file() and common.read(c['base']/'protocol.json')!=c['ident']:raise RuntimeError('Diagnostic protocol mismatch')
        if a.execute:common.write(c['base']/'protocol.json',c['ident'])
        for name,s in VARIANTS[ds].items():
            prior.NAME=name;prior.SETTING=s;c['lexical']=ExactLemmaKG(lex) if s['kg_variant']=='lemma_id' else lex
            print('\nDIAGNOSTIC',ds,name,common.canon(s),flush=True)
            m=run(c)
            if m is not None:results[ds][name]=m
        if a.execute:
            # Preserve old scores and compare, but do not change previously locked selection.
            old={}
            for name in prior.CANDIDATES[ds]:
                f=c0['base']/name/'tune'/'metrics.json'
                if f.is_file():old[name]=common.read(f)['f1']
            ranking=sorted(list(old.items())+[(n,m['f1']) for n,m in results[ds].items()],key=lambda x:-x[1]); print('COMBINED RANKING, SAME 40 ROWS:',ds,ranking,flush=True)
            common.write(repo/ROOT/ds/'ranking.json',{'previous':old,'diagnostic':{n:m['f1'] for n,m in results[ds].items()},'ranking':ranking})
    if a.execute:common.write(repo/ROOT/'summary_probe.json',results)

if __name__=='__main__':main()
