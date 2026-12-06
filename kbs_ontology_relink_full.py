#!/usr/bin/env python3
"""Full local ontology relinking using the validated pilot configuration.
Separate output; per-document resume; no generative or paid calls.
Requires kbs_ontology_relink_pilot.py and its original dependencies.
"""
import argparse, collections as C, fcntl, math, os, gc
from pathlib import Path
import kbs_ontology_relink_pilot as pilot
import kbs_gemma_ograg_local as og
import kbs_ontology_retrieval_audit as audit
import kbs_ontology_repair_preflight as repair

ROOT=og.ROOT/'results/kbs_ontology_repaired_v1'
EXPECTED_DIGEST='0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f'

def valid(v):
    if not isinstance(v,list) or not v or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in v) or not any(v):raise RuntimeError('Invalid embedding')
    return v

def cosine(a,b):
    if len(a)!=len(b):raise RuntimeError('Embedding dimension mismatch')
    return sum(x*y for x,y in zip(a,b))/math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))

class Embeddings:
    def __init__(self,a,model):
        self.a=a;self.model=model;self.cache=C.OrderedDict();self.pinned={};self.dim=None;self.calls=0
    def legacy(self,t):
        self.calls+=1
        return valid(pilot.local_api(self.a.ollama_port,'embeddings',{'model':self.model['name'],'prompt':t,'options':{'num_gpu':0},'keep_alive':'5m'}).get('embedding'))
    def batch(self,ts):
        if self.a.embed_batch==1:return [self.legacy(t) for t in ts]
        self.calls+=1
        result=pilot.local_api(self.a.ollama_port,'embed',{'model':self.model['name'],'input':ts,'options':{'num_gpu':0},'keep_alive':'5m','truncate':False}).get('embeddings')
        if not isinstance(result,list) or len(result)!=len(ts):raise RuntimeError('Batch embedding response count mismatch; use --embed-batch 1 for the original API')
        return [valid(v) for v in result]
    def verify(self,ts):
        if self.a.embed_batch==1:return
        ref=[self.legacy(t) for t in ts];new=self.batch(ts)
        sims=[cosine(x,y) for x,y in zip(ref,new)]
        if min(sims)<0.99999 or any(abs(cosine(ref[i],ref[j])-cosine(new[i],new[j]))>1e-5 for i in range(len(ts)) for j in range(len(ts))):raise RuntimeError('Batch API not equivalent on preflight; use --embed-batch 1 before creating checkpoints')
        print('BATCH EMBEDDING EQUIVALENCE',sims,flush=True)
    def prefetch(self,ts):
        unique=list(dict.fromkeys(t for t in ts if t and t.strip()))
        missing=[t for t in unique if t not in self.cache and t not in self.pinned]
        for i in range(0,len(missing),self.a.embed_batch):
            texts=missing[i:i+self.a.embed_batch]
            for t,v in zip(texts,self.batch(texts)):
                if self.dim is None:self.dim=len(v)
                if len(v)!=self.dim:raise RuntimeError('Embedding dimension changed')
                self.cache[t]=v
        # All texts in this group remain available to native linker calls.
        for t in unique:
            if t in self.cache:self.cache.move_to_end(t)
    def __call__(self,t,backend=None):
        if backend not in (None,'ollama'):raise RuntimeError('Nonlocal backend denied')
        if t in self.pinned:return self.pinned[t]
        if t not in self.cache:self.prefetch([t])
        return self.cache[t]
    def trim(self):
        while len(self.cache)>8192:self.cache.popitem(last=False)

def run(a,ds,cfg,archive,model,embeddings):
    from rdflib import Graph
    from ragtree.ontologies.loader import OntologyIndex
    from ragtree.ontologies.linking import embedding as emb
    onto=og.ONTO[ds];ttl=og.ROOT/cfg['ontology'][onto]
    raw,linked,merged,alignment=audit.load_pop(ds,cfg);del linked,merged
    g=Graph().parse(str(ttl),format='turtle')
    inventory=pilot.class_inventory(g,implicit=(ds=='maven_ere'))
    concepts=pilot.concepts_from_graph(g,inventory);del g;gc.collect()
    if not concepts:raise RuntimeError('Empty class inventory')
    ident={'dataset':ds,'archive_sha':archive,'script_sha':og.fhash(__file__),'pilot_sha':og.fhash(pilot.__file__),'repair_sha':og.fhash(repair.__file__),'ontology_sha':og.fhash(ttl),'alignment':alignment,'embedding_model':model,'embedding_api':'legacy' if a.embed_batch==1 else 'batch','embedding_batch_size':a.embed_batch,'top_k':3,'min_score':0.3,'class_inventory':inventory,'concepts':[{'uri':c.uri,'label':c.label,'description':c.description} for c in concepts],'population_sha':og.digest([(i,og.alignment(d)) for i,d in raw])}
    target=ROOT/'relink'/ds;target.mkdir(parents=True,exist_ok=True);p=target/'protocol.json'
    if p.exists() and og.load(p)!=ident:raise RuntimeError('Relink protocol mismatch; do not overwrite '+str(p))
    proto=og.digest(ident)
    class Linker(emb.EmbeddingOntologyLinker):
        def _build_entity_text_representation(self,d,eid,e):
            return repair.causalbank_text(d,e) if ds=='causalbank' else super()._build_entity_text_representation(d,eid,e)
    def record(i,d):return target/'rows'/f'{i:06d}-{og.alignment(d)[:24]}.json'
    def checked(i,d):
        r=og.load(record(i,d))
        if r['protocol_sha']!=proto or r['row_index']!=i or r['row_sha']!=og.alignment(d):raise RuntimeError('Relink checkpoint mismatch')
        links=r['ontology_links']
        if not isinstance(links,dict) or links.get('_meta',{}).get('ontology_key')!=onto or not set(links.get('by_entity',{})).issubset(d.get('entities',{})):raise RuntimeError('Invalid linked row')
        return links
    pending=[(i,d) for i,d in raw if not record(i,d).exists()]
    print(ds,'documents',len(raw),'cached',len(raw)-len(pending),'pending',len(pending),flush=True)
    if pending:
        proto_linker=object.__new__(Linker)
        ctexts=[c.label+(f'. {c.description}' if c.description else '') for c in concepts]
        probe=ctexts[:2]+[proto_linker._build_entity_text_representation(pending[0][1],eid,e) for eid,e in list(pending[0][1]['entities'].items())[:2]]
        embeddings.verify([x for x in probe if x.strip()])
        og.write(p,ident)
        embeddings.prefetch(ctexts);embeddings.pinned={t:embeddings(t) for t in ctexts}
        emb.embed_text=embeddings
        linker=Linker(ontology_index=OntologyIndex(concepts),backend='ollama',method='llm_embedding',ontology_key=onto)
        done=len(raw)-len(pending)
        for start in range(0,len(pending),16):
            group=pending[start:start+16]
            texts=[linker._build_entity_text_representation(d,eid,e) for _,d in group for eid,e in d.get('entities',{}).items()]
            embeddings.prefetch(texts)
            for i,d in group:
                links=linker.link_document(d,top_k=3,min_score=.3)
                og.write(record(i,d),{'protocol_sha':proto,'row_index':i,'row_sha':og.alignment(d),'ontology_links':links});done+=1
            embeddings.trim();print(ds,'LINKED',done,'/',len(raw),'embedding requests',embeddings.calls,flush=True)
        embeddings.pinned={}
    elif not p.exists():raise RuntimeError('Missing relink protocol')
    # Assemble row-aligned output only after all documents are verified.
    dest=ROOT/'links'/f'{ds}.jsonl';dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');counts=C.Counter();hist=C.Counter()
    with tmp.open('w',encoding='utf8') as f:
        import json
        for i,d in raw:
            links=checked(i,d);items,_,_=audit.candidates(links)
            for _,c in items:hist[c['concept_uri']]+=1
            counts['docs']+=1;counts['entities']+=len(d.get('entities',{}));counts['linked_entities']+=len({e for e,c in items});counts['docs_with_links']+=bool(items)
            f.write(json.dumps(dict(d,ontology_links=links),ensure_ascii=False)+'\n')
    os.replace(tmp,dest)
    if not counts['docs_with_links']:raise RuntimeError('All links empty')
    report={'protocol_sha':proto,'links_sha':og.fhash(dest),'raw_sha':alignment['raw_sha256'],'ontology_sha':ident['ontology_sha'],'counts':dict(counts),'candidate_histogram':dict(hist),'model':model,'archive_sha':archive,'path':str(dest)}
    og.write(ROOT/'links'/f'{ds}.manifest.json',report)
    print('RELINK FULL COMPLETE',ds,report,flush=True)

def main():
    import yaml
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',default='causalbank,maven_ere');p.add_argument('--ollama-port',type=int,default=11434);p.add_argument('--embedding-model',default='nomic-embed-text');p.add_argument('--embed-batch',type=int,default=32);a=p.parse_args()
    datasets=a.datasets.split(',')
    if not 1<=a.embed_batch<=128 or not 1<=a.ollama_port<=65535 or len(set(datasets))!=len(datasets) or any(x not in ('causalbank','maven_ere') for x in datasets):p.error('Invalid arguments')
    archive=og.verify();cfg=yaml.safe_load(og.read(og.ARCH/'configs/default.yaml'));model=pilot.model_check(a.ollama_port,a.embedding_model)
    if model['digest']!=EXPECTED_DIGEST:raise RuntimeError('Embedding digest differs from the successful pilot')
    print('LOCAL MODEL',model,'CPU only; no generative calls',flush=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.relink.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        e=Embeddings(a,model)
        for ds in datasets:run(a,ds,cfg,archive,model,e)
if __name__=='__main__':main()
