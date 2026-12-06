import argparse, tempfile, os, json
from pathlib import Path
import kbs_byokg_cot_closeout as a
archive=a.verify()
from ragtree.processing.orchestrators import relations_runner as runner
from ragtree.processing.rag.strategies.chain_of_thought import ChainOfThoughtRelationStrategy
from ragtree.evaluation.relations.metrics import RelationEvalAggregator
import yaml
cfg=yaml.safe_load((a.ARCH/'configs/default.yaml').read_text());calls=[]
def fake(port,path,body=None):
 assert port==8000
 if path=='models':return {'data':[{'id':a.MODEL,'max_model_len':65536}]}
 assert path=='chat/completions' and body['model']==a.MODEL and 'max_tokens' not in body and 'temperature' not in body
 calls.append(body)
 prompt=body['messages'][-1]['content'];answer='E1 causes E2.' if 'Think step-by-step' in prompt else '{"CAUSE":[["E1","E2"]]}'
 return {'choices':[{'finish_reason':'stop','message':{'content':answer}}],'usage':{'prompt_tokens':10,'completion_tokens':5,'total_tokens':15}}
a.local_api=fake
with tempfile.TemporaryDirectory() as td:
 repo=Path(td);os.chdir(repo)
 a.SIZES={'eventstoryline':3}
 ds='eventstoryline';p=repo/cfg['datasets']['preprocessed'][ds];p.parent.mkdir(parents=True)
 docs=[{'document_id':'same','type':'full','text':'A causes B','entities':{},'relations':{'CAUSE':[['E1','E2']]}},{'document_id':'same','type':'cross','text':'C causes D','entities':{},'relations':{'CAUSE':[['E1','E2']]}},{'document_id':'third','type':'full','text':'E causes F','entities':{},'relations':{'CAUSE':[['E1','E2']]}}]
 p.write_text('\n'.join(json.dumps(d) for d in docs)+'\n')
 pop=list(enumerate(docs));pred=dict(docs[0],pred_relations=docs[0]['relations']);matched,bad,amb=a.align([pred],pop);assert set(matched)=={0} and not bad and not amb
 matched,bad,amb=a.align([{'document_id':'same','pred_relations':{}}],pop);assert amb and not matched
 args=argparse.Namespace(datasets=ds,missing_from=None,execute=False,port=8000,temperature=None,max_tokens=None,reasoning_effort=None,sample='1',workers=2,batch=2)
 a.run_cot(repo,cfg,runner,ChainOfThoughtRelationStrategy,RelationEvalAggregator,archive,args);assert len(calls)==0
 args.execute=True;a.run_cot(repo,cfg,runner,ChainOfThoughtRelationStrategy,RelationEvalAggregator,archive,args);assert len(calls)==2
 args.sample='all';a.run_cot(repo,cfg,runner,ChainOfThoughtRelationStrategy,RelationEvalAggregator,archive,args);assert len(calls)==6
 a.run_cot(repo,cfg,runner,ChainOfThoughtRelationStrategy,RelationEvalAggregator,archive,args);assert len(calls)==6
 out=repo/'results/kbs_closeout_local_v1/cot/eventstoryline/full/eval_3/metrics.json';assert a.read(out)['metrics']['micro']['f1']==1
 source=repo/'prior.jsonl';source.write_text(json.dumps(pred)+'\n');args.missing_from=str(source);a.run_cot(repo,cfg,runner,ChainOfThoughtRelationStrategy,RelationEvalAggregator,archive,args);assert len(calls)==10
 print('PASS: strict row alignment incl duplicate IDs, dry-run, two archived CoT calls, pilot/full checkpoint reuse, separate missing-only supplement, evaluator')
