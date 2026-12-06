#!/usr/bin/env python3
"""Rebuild the historical indexes into isolated output directories; no generative LLM calls."""
import argparse, csv, hashlib, importlib.util, json, os, platform, subprocess, sys, time
from pathlib import Path

DATA = {
 'eventstoryline': ('owltime','OWLTime/time.ttl','full',10,119,147,27),
 'fincausal': ('fibocoreplus','FIBO-CorePlus/fibo-core-plus.ttl','train.csv',None,48,24,24),
 'docred_causal': ('docredontology','DocREDOntology/ontology.ttl','train_annotated',None,59493,38180,4580),
 'causalbank': ('wordnet','WordNet/wnfull.ttl','resulted_from',None,173,2402,10),
 'maven_ere': ('EventKG','EventKG/EventKGSchema.ttl','train',None,67146,36316,8323),
}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def dump(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')

def write_csv(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def kgpath(repo,ds):
 _,_,typ,lim,*_=DATA[ds]
 return repo/'data/kg'/f'{ds}__types={typ}_skip=0_limit={lim}__kg.json'

def source_for_kg(repo,kg):
 meta=json.loads(kg.read_text()); raw=meta.get('source_path')
 if raw:
  p=Path(raw);p=p if p.is_absolute() else repo/p
  if p.is_file(): return p
 raise RuntimeError(f'Cannot resolve historical source_path in {kg}; do not substitute a different dataset.')

def inventory(repo,ds):
 key,ttl,typ,lim,n,e,c=DATA[ds]; kg=kgpath(repo,ds); ttl=repo/'data/ontology'/ttl
 row={'dataset':ds,'historical_nodes':n,'historical_edges':e,'historical_communities':c,'kg_path':str(kg),'ttl_path':str(ttl),'kg_present':kg.is_file(),'ttl_present':ttl.is_file()}
 if kg.is_file():
  row['kg_bytes']=kg.stat().st_size; row['kg_sha256']=sha(kg)
  stats=json.loads(kg.read_text()).get('stats',{});row.update({f'kg_{k}':v for k,v in stats.items() if isinstance(v,(int,float,str))})
 if ttl.is_file():row['ttl_bytes']=ttl.stat().st_size;row['ttl_sha256']=sha(ttl)
 # Read persisted vector counts; no model loads. A distinct historical index is not silently selected.
 chunks=repo/'data/indices/chunk_orag'/key/'BAAI__bge-m3'
 expected={'eventstoryline':'5e35260c5c36','fincausal':'ceb6e240dbb6','docred_causal':'36863800a0d8','causalbank':'05764d42922d','maven_ere':'5b25e82e8316'}[ds]
 root=chunks/f'hier_sizes=512-128_leaf=1_sha={expected}'
 row['historical_chunk_index']=str(root);row['chunk_index_present']=root.is_dir()
 comm=repo/'data/kg_community'/ds
 try:
  import faiss
  files=[p for p in root.rglob('*') if p.is_file() and (p.suffix in ('.index','.faiss') or p.name=='index.faiss')]
  if len(files)==1: row['chunk_index_vectors']=faiss.read_index(str(files[0])).ntotal
  else: row['chunk_index_candidates']=json.dumps([str(p) for p in files])
 except Exception as exc:row['chunk_inventory_note']=str(exc)
 try:
  import numpy as np
  for name in ('node','community','sentence'):
   p=comm/f'embeddings.{name}_vectors.npy'
   if p.is_file():row[f'{name}_vectors']=int(np.load(p,mmap_mode='r').shape[0])
 except Exception as exc:row['community_inventory_note']=str(exc)
 if (comm/'meta.json').is_file():
  meta=json.loads((comm/'meta.json').read_text());row['community_sentence_index']=meta.get('build_sentence_index');row['community_metadata_communities']=meta.get('num_communities')
 return row

def kg_worker(args):
 repo=Path(args.repo).resolve(); archive=Path(args.archive).resolve(); ds=args.kg_worker; dest=Path(args.worker_output)
 sys.path.insert(0,str(archive)); sys.path.insert(1,str(repo))
 source=archive/'scripts/build_kg_from_preprocessed.py'; spec=importlib.util.spec_from_file_location('original_kg_builder',source); mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 from ragtree.kg.local_graphstore import LocalGraphStore
 old=kgpath(repo,ds); inp=source_for_kg(repo,old); olddata=json.loads(old.read_text()); _,_,typ,lim,*_=DATA[ds]
 start=time.perf_counter(); graph=LocalGraphStore(); nd=nt=0
 for d in mod._iter_docs(inp,doc_types=[typ],skip=0,limit=lim):
  nd+=1
  ents=d.get('entities') or {}
  if isinstance(ents,dict):
   for eid,meta in ents.items():
    if isinstance(eid,str) and isinstance(meta,dict):graph.upsert_node(eid,{'type':meta.get('type'),'mentions':meta.get('mentions',[])})
  for h,r,t,m in mod._extract_triples_from_doc(d):graph.add_edge(h,r,t,m);nt+=1
 stats={'num_docs':nd,'num_triples':nt,'num_nodes':len(graph._nodes),'num_edges':len(graph._edges)}
 payload={**olddata,'stats':stats,'graph':graph.to_dict()};dump(dest/'rebuilt_kg.json',payload); elapsed=time.perf_counter()-start
 match=payload['graph']==olddata.get('graph') and stats==olddata.get('stats')
 dump(dest/'kg_timing.json',{'build_and_write_seconds':elapsed,'stats':stats,'matches_historical':match,'source_sha256':sha(inp),'historical_kg_sha256':sha(old)})
 if not match: raise RuntimeError('Rebuilt graph differs from historical graph; timing cannot represent historical inputs.')

def run(args):
 repo=Path(args.repo).resolve(); arch=repo/'kbs_kgrag_original' if not args.archive else Path(args.archive).resolve();out=Path(args.output).resolve()
 if out.exists():raise SystemExit(f'Output already exists: {out}. Choose a fresh directory.')
 out.mkdir(parents=True); selected=list(DATA) if args.datasets=='all' else args.datasets.split(','); stages=args.stages.split(',')
 if set(selected)-DATA.keys() or set(stages)-{'kg','chunk','community'}:raise SystemExit('Unknown dataset/stage')
 rows=[inventory(repo,ds) for ds in selected];write_csv(out/'index_inventory.csv',rows)
 dump(out/'environment.json',{'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'python':sys.version,'repo':str(repo),'archive':str(arch),'offline_model_cache':True,'command':sys.argv,'date':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
 if not args.execute:
  print('Inventory only:',out/'index_inventory.csv');return
 results=[]; env=os.environ.copy();env.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','PYTHONPATH':os.pathsep.join([str(arch),str(repo),env.get('PYTHONPATH','')])})
 # Strip common paid LLM credentials; original index builders only use cached local embedding models.
 for k in list(env):
  if any(s in k.upper() for s in ('OPENROUTER_API_KEY','OPENAI_API_KEY','ANTHROPIC_API_KEY')):env.pop(k,None)
 for ds in selected:
  key,ttl,*_=DATA[ds]
  for stage in stages:
   for rep in range(1,args.repeats+1):
    dest=out/ds/stage/f'rep{rep}';dest.mkdir(parents=True); row={'dataset':ds,'stage':stage,'repeat':rep,'status':'failed','wall_seconds':None,'artifact_bytes':None}
    try:
     filename={'kg':'build_kg_from_preprocessed.py','chunk':'build_chunk_orag_index.py','community':'build_community_kgrag_index.py'}[stage]
     builder=arch/'scripts'/filename
     if not builder.is_file():raise RuntimeError(f'Archived builder missing: {builder}. No unverified substitution.')
     row['builder_sha256']=sha(builder)
     if stage=='kg':
      kg=kgpath(repo,ds); source_for_kg(repo,kg)
      cmd=[sys.executable,str(Path(__file__).resolve()),'--repo',str(repo),'--archive',str(arch),'--kg-worker',ds,'--worker-output',str(dest)]
      row['input_sha256']=sha(kg)
     elif stage=='chunk':
      src=repo/'data/ontology'/ttl
      if not src.is_file():raise FileNotFoundError(src)
      row['input_sha256']=sha(src)
      cmd=[sys.executable,str(builder),'--ontology-key',key,'--ttl-path',str(src),'--output-dir',str(dest/'index'),'--embed-model','BAAI/bge-m3','--chunk-sizes','512,128','--chunk-overlap','128','--device','cpu','--batch-size','8']
     else:
      src=kgpath(repo,ds)
      if not src.is_file():raise FileNotFoundError(src)
      row['input_sha256']=sha(src)
      cmd=[sys.executable,str(builder),'--dataset-key',ds,'--kg-path',str(src),'--output-dir',str(dest/'index'),'--device','cpu']
     row['command']=json.dumps(cmd);print(f'BUILD {ds} {stage} rep={rep}',flush=True)
     t=time.perf_counter()
     with (dest/'build.log').open('w') as f:
      proc=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT)
     elapsed=time.perf_counter()-t;row['process_elapsed_seconds']=elapsed;row['exit_code']=proc.returncode
     if proc.returncode:raise RuntimeError(f'Builder exited {proc.returncode}; see {dest}/build.log')
     if stage=='kg':
      result=json.loads((dest/'kg_timing.json').read_text());row.update(result);row['wall_seconds']=result['build_and_write_seconds']
     else:
      files=[p for p in (dest/'index').rglob('*') if p.is_file()];indexes=[p for p in files if p.suffix in ('.index','.faiss')]
      if not indexes:raise RuntimeError('Builder returned success but no FAISS file found')
      import faiss
      row['index_vector_counts']=json.dumps({str(p.relative_to(dest)):int(faiss.read_index(str(p)).ntotal) for p in indexes})
      if stage=='community':
       metas=list((dest/'index').rglob('meta.json'))
       if len(metas)!=1:raise RuntimeError('Community index metadata missing/ambiguous')
       m=json.loads(metas[0].read_text());row['num_communities']=m.get('num_communities');row['num_edges']=m.get('num_edges');row['sentence_index']=m.get('build_sentence_index')
       if m.get('num_edges')!=DATA[ds][5] or m.get('num_communities')!=DATA[ds][6] or m.get('build_sentence_index') is not False:raise RuntimeError('Community index differs from historical preflight counts/settings')
      row['wall_seconds']=elapsed
     row['artifact_bytes']=sum(p.stat().st_size for p in dest.rglob('*') if p.is_file() and p.name!='build.log');row['status']='measured_rebuild'
    except Exception as exc:row['error']=str(exc)
    results.append(row);write_csv(out/'index_build_times.csv',results);print(row['status'],row.get('wall_seconds'),row.get('error',''),flush=True)
 # Per-stage per-dataset median; never treat failed runs as zero.
 import statistics
 summary=[]
 for ds in selected:
  for stage in stages:
   rr=[r['wall_seconds'] for r in results if r['dataset']==ds and r['stage']==stage and r['status']=='measured_rebuild']
   summary.append({'dataset':ds,'stage':stage,'successful_repeats':len(rr),'median_seconds':statistics.median(rr) if rr else '', 'min_seconds':min(rr) if rr else '', 'max_seconds':max(rr) if rr else '', 'provenance':'measured rebuild, not historical runtime' if rr else 'unavailable'})
 write_csv(out/'index_build_summary.csv',summary);print('RESULTS:',out/'index_build_summary.csv')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',default='.');p.add_argument('--archive');p.add_argument('--output',default='results/kbs_index_timing');p.add_argument('--datasets',default='all');p.add_argument('--stages',default='kg,chunk,community');p.add_argument('--repeats',type=int,default=1);p.add_argument('--execute',action='store_true');p.add_argument('--kg-worker');p.add_argument('--worker-output');a=p.parse_args()
 if a.repeats<1:p.error('--repeats must be positive')
 if a.kg_worker:kg_worker(a)
 else:run(a)
