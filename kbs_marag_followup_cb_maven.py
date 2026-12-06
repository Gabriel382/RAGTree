#!/usr/bin/env python3
"""Extend CausalBank diagnostic winner; test complete demonstrations for MAVEN-ERE.
Requires unchanged diagnostic, bounded, and DocRED runners and archived sources.
No edits to existing source or locked configurations. New MAVEN probes use the same 40 tuning rows.
"""
from __future__ import annotations
import argparse, copy, json, os
from pathlib import Path
import kbs_marag_causalbank_maven_diagnostic as diag
import kbs_marag_dataset_specific_bounded as prior
import kbs_marag_docred_tune_final as common

DIAG_SHA = 'f333a2d2b1cfaed0f11923710a8f8af663a4112182f9a7899e92a164b79bd4a2'
MAVEN_ROOT = Path('results/kbs_provider_ab/marag_maven_complete_shots_v1')
MAVEN_VARIANTS = {
    'full_shots_16_8_4': diag.setting((16384,8192,4096),compact=False),
    'full_shots_compact_16_8_4': diag.setting((16384,8192,4096),compact=True),
}

def full_shot_block(strategy, shots, labels):
    if len(shots)!=3: raise RuntimeError('Expected exactly three demonstration rows')
    blocks=[]
    for i,ex in enumerate(shots,1):
        entities=ex.get('entities') or {}; rels=ex.get('relations') or {}
        out={r:[] for r in labels}
        for r in labels:
            for p in rels.get(r,[]):
                if not isinstance(p,(list,tuple)) or len(p)!=2 or not all(isinstance(z,str) for z in p):
                    raise RuntimeError('Malformed demonstration relation')
                if not all(z in entities for z in p):
                    raise RuntimeError('Demonstration relation references a missing entity')
                out[r].append(list(p))
        # Preserve the original query entity formatter; do not introduce CausalBank-specific instructions.
        text=strategy._doc_text_block(ex)
        ent=strategy._entities_block(ex)
        missing={z for pairs in out.values() for pair in pairs for z in pair if not any(line.startswith(z+'\t') for line in ent.splitlines())}
        if missing: raise RuntimeError('Original entity formatter omitted demonstration endpoints: '+repr(missing))
        blocks.append(f'### Example {i}\nText:\n{text}\n\nEntities:\n{ent}\n\nGold output JSON:\n'+json.dumps(out,ensure_ascii=False))
    return '\n\n'.join(blocks)

def maven_adapter(Strategy, base, key):
    Parent=diag.make_adapter(Strategy,base,key)
    class FullExamples(Parent):
        def _few_shot_block(self,few_shots,allowed_relation_types):
            return full_shot_block(self,few_shots,allowed_relation_types)
    return FullExamples

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['causalbank-final','maven-probe'],required=True)
    p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48)
    p.add_argument('--execute',action='store_true'); a=p.parse_args()
    if min(a.workers,a.batch)<1:p.error('positive workers and batch required')
    if prior.filehash(diag.__file__)!=DIAG_SHA or prior.filehash(prior.__file__)!=diag.PARENT_SHA:
        raise RuntimeError('Existing runner hash mismatch; use the unchanged original scripts')
    repo=Path.cwd(); archive=common.verify();lockhash=prior.verify_locked_config(repo)
    import yaml
    from ragtree.processing.rag.strategies.marag_relations import MARagRelationStrategy,MARAGParams,StateGraph
    from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    from ragtree.evaluation.relations.runner import evaluate_relations
    from ragtree.kg.local_graphstore import LocalGraphStore
    launcher=prior.load_module('followup_original_marag_launcher',common.ARCH/'scripts/run_marag_relations.py')
    builder=prior.load_module('followup_original_kg_builder',common.ARCH/'scripts/build_kg_from_preprocessed.py')
    cfg=yaml.safe_load((common.ARCH/'configs/default.yaml').read_text())
    llmc,_=launcher._build_llm_config(cfg,llm_section='marag',backend_override='openrouter',model_override=common.MODEL)
    key=os.environ.get('OPENROUTER_API_KEY')
    if a.execute and not key:raise RuntimeError('OPENROUTER_API_KEY missing')
    if StateGraph is None:raise RuntimeError('Install langgraph on server')
    ds='causalbank' if a.stage=='causalbank-final' else 'maven_ere'
    c0=prior.prepare(repo,ds,cfg,launcher,builder,LocalGraphStore,archive,lockhash)
    if not (c0['base']/'protocol.json').is_file():raise RuntimeError('Missing previous bounded protocol')
    oldroot=repo/diag.ROOT/ds
    oldident=dict(c0['ident'],diagnostic_runner=DIAG_SHA,parent_protocol_sha=common.sha(c0['ident']),diagnostic_candidates=diag.VARIANTS[ds])
    if common.read(oldroot/'protocol.json')!=oldident:raise RuntimeError('Previous diagnostic protocol mismatch')
    ranking=common.read(oldroot/'ranking.json')['ranking']
    c=dict(c0)
    def run():
        return prior.run(c,a,MARagRelationStrategy,MARAGParams,SubOntologyRetriever,RelationEvalAggregator,evaluate_relations,llmc,key)
    if ds=='causalbank':
        name='dense_complete_shots'
        if not ranking or ranking[0][0]!=name:raise RuntimeError('Unexpected diagnostic winner')
        prior.NAME=name;prior.SETTING=diag.VARIANTS[ds][name];prior.make_adapter=diag.make_adapter
        c['base']=oldroot;c['ident']=oldident;a.stage='final'
        print('FIXED CAUSALBANK DIAGNOSTIC WINNER:',name,'previous tuning F1=',ranking[0][1],flush=True)
        print('Existing diagnostic identity retained; all existing records reused.',flush=True)
        m=run()
        if a.execute:common.write(oldroot/'summary_dense_complete_final.json',m)
    else:
        c['base']=repo/MAVEN_ROOT/ds
        c['ident']=dict(c0['ident'],previous_diagnostic_sha=common.sha(oldident),followup_runner=prior.filehash(__file__),new_variants=MAVEN_VARIANTS)
        pp=c['base']/'protocol.json'
        if pp.exists() and common.read(pp)!=c['ident']:raise RuntimeError('MAVEN follow-up protocol mismatch')
        # All examples must be renderable before inference. No new evaluation gold is used.
        probe=object.__new__(MARagRelationStrategy);probe.params=MARAGParams(keep_debug=False)
        labels=sorted({r for ex in c['shots'] for r in (ex.get('relations') or {}) if r!='null'})
        block=full_shot_block(probe,c['shots'],labels)
        print('FULL DEMONSTRATIONS VERIFIED:',len(c['shots']),'rows;',len(block),'characters;',labels,flush=True)
        prior.make_adapter=maven_adapter;a.stage='tune'
        if a.execute:common.write(pp,c['ident'])
        scores={}
        for name,s in MAVEN_VARIANTS.items():
            prior.NAME=name;prior.SETTING=s
            print('MAVEN COMPLETE SHOTS:',name,common.canon(s),flush=True)
            m=run()
            if m is not None:scores[name]=m
        if a.execute:
            combined=sorted(ranking+[[n,m['f1']] for n,m in scores.items()],key=lambda x:-x[1])
            common.write(c['base']/'summary_probe.json',{'previous_ranking':ranking,'new_results':scores,'combined_ranking':combined})
            print('COMBINED RANKING, SAME 40 ROWS:',combined,flush=True)

if __name__=='__main__':main()
