#!/usr/bin/env python3
"""One final MAVEN-ERE probe: explicit medium reasoning, all else fixed.
Uses the existing 40 tuning rows and original archived agents. Selects once;
reports full-population and tuning/demo-excluded results separately.
"""
from __future__ import annotations
import argparse, os
from pathlib import Path
import kbs_marag_dataset_specific_bounded as prior
import kbs_marag_docred_tune_final as common

PARENT_SHA = 'e6c5918880254fb7b7c30916363870a6272f4dd359d5f5bc9de2599aaa6b5356'
NAME = 'medium_16_8_4'
SETTING = prior.setting((16384,8192,4096), effort='medium')
ROOT = Path('results/kbs_provider_ab/marag_maven_last_medium_v1/maven_ere')
FOLLOWUP = Path('results/kbs_provider_ab/marag_maven_complete_shots_v1/maven_ere/summary_probe.json')

def choose(old_f1, new_f1):
    return NAME if new_f1 > old_f1 else 'docred_transfer'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['probe','final'],required=True)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--execute',action='store_true'); a=p.parse_args()
    if min(a.workers,a.batch)<1:p.error('workers and batch must be positive')
    if prior.filehash(prior.__file__)!=PARENT_SHA:raise RuntimeError('Bounded runner SHA mismatch')
    repo=Path.cwd(); archive=common.verify(); lockhash=prior.verify_locked_config(repo)
    import yaml
    from ragtree.processing.rag.strategies.marag_relations import MARagRelationStrategy,MARAGParams,StateGraph
    from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    from ragtree.evaluation.relations.runner import evaluate_relations
    from ragtree.kg.local_graphstore import LocalGraphStore
    if StateGraph is None:raise RuntimeError('Install langgraph in existing venv')
    launcher=prior.load_module('last_medium_launcher',common.ARCH/'scripts/run_marag_relations.py')
    builder=prior.load_module('last_medium_builder',common.ARCH/'scripts/build_kg_from_preprocessed.py')
    cfg=yaml.safe_load((common.ARCH/'configs/default.yaml').read_text())
    llmc,_=launcher._build_llm_config(cfg,llm_section='marag',backend_override='openrouter',model_override=common.MODEL)
    key=os.environ.get('OPENROUTER_API_KEY')
    if a.execute and not key:raise RuntimeError('OPENROUTER_API_KEY missing')
    c0=prior.prepare(repo,'maven_ere',cfg,launcher,builder,LocalGraphStore,archive,lockhash)
    if not (c0['base']/'protocol.json').is_file():raise RuntimeError('Missing bounded protocol')
    baseline=common.read(c0['base']/'docred_transfer'/'tune'/'metrics.json')
    oldlock=common.read(c0['base']/'selected.json')
    oldranking=common.read(repo/FOLLOWUP)['combined_ranking']
    if oldlock['winner']!='docred_transfer' or oldlock['setting']!=prior.TRANSFER or oldlock['protocol_sha']!=common.sha(c0['ident']):raise RuntimeError('Unexpected prior lock')
    if not oldranking or oldranking[0][0]!='docred_transfer' or abs(oldranking[0][1]-baseline['f1'])>1e-8:raise RuntimeError('Previous ranking mismatch')
    c=dict(c0); c['base']=repo/ROOT
    c['ident']=dict(c0['ident'],last_medium_runner=prior.filehash(__file__),parent_protocol_sha=common.sha(c0['ident']),previous_ranking=oldranking,new_variant={NAME:SETTING})
    pp=c['base']/'protocol.json'; lock=c['base']/'selected.json'
    if pp.exists() and common.read(pp)!=c['ident']:raise RuntimeError('New protocol mismatch')
    def run(ctx):
        return prior.run(ctx,a,MARagRelationStrategy,MARAGParams,SubOntologyRetriever,RelationEvalAggregator,evaluate_relations,llmc,key)
    if a.stage=='probe':
        prior.NAME=NAME; prior.SETTING=SETTING; a.stage='tune'
        print('CONTROLLED MEDIUM PROBE:',common.canon(SETTING),flush=True)
        if a.execute:common.write(pp,c['ident'])
        m=run(c)
        if a.execute:
            winner=choose(baseline['f1'],m['f1'])
            selected=dict(winner=winner,setting=SETTING if winner==NAME else prior.TRANSFER,protocol_sha=common.sha(c['ident']),tuning_n=len(c['tune']),ranking=sorted(oldranking+[[NAME,m['f1']]],key=lambda z:-z[1]))
            if lock.exists() and common.read(lock)!=selected:raise RuntimeError('Existing selection mismatch')
            common.write(lock,selected); print('WINNER LOCKED:',common.canon(selected),flush=True)
    else:
        if not pp.exists() or not lock.exists():raise RuntimeError('Complete medium probe first')
        sel=common.read(lock)
        m=common.read(c['base']/NAME/'tune'/'metrics.json')
        winner=choose(baseline['f1'],m['f1'])
        if sel['protocol_sha']!=common.sha(c['ident']) or sel['winner']!=winner or sel['setting']!=(SETTING if winner==NAME else prior.TRANSFER):raise RuntimeError('Invalid selection')
        prior.NAME=winner;prior.SETTING=sel['setting']
        print('FINAL FIXED WINNER:',winner,'; reuse existing records',flush=True)
        result=run(c if winner==NAME else c0)
        if a.execute:common.write(c['base']/'summary_final.json',result)

if __name__=='__main__':main()
