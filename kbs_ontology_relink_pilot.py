#!/usr/bin/env python3
"""Local embedding-only pilot. Keep historical files and models untouched.
Requires the three previous audit/OG-RAG scripts and the verified source archive.
No generative LLM calls, no OpenRouter. Do not treat generic class links as
proof of useful semantic evidence. Outputs a separate pilot condition.
"""
import argparse, collections as C, functools, json, math, os, re, time
from pathlib import Path
from urllib import request
import kbs_gemma_ograg_local as og
import kbs_ontology_retrieval_audit as audit
import kbs_ontology_repair_preflight as repair


def class_inventory(g, implicit=False):
    from rdflib import URIRef
    from rdflib.namespace import RDF, RDFS, OWL, XSD
    explicit={s for s in g.subjects(RDF.type,OWL.Class) if isinstance(s,URIRef)}
    evidence=C.defaultdict(set)
    for s in explicit:evidence[s].add('explicit_owl_class')
    if implicit:
        for s in g.subjects(RDF.type,RDFS.Class):
            if isinstance(s,URIRef):evidence[s].add('explicit_rdfs_class')
        for p in (RDFS.domain,RDFS.range):
            for _,_,o in g.triples((None,p,None)):
                if isinstance(o,URIRef):evidence[o].add(str(p))
        for s,_,o in g.triples((None,RDFS.subClassOf,None)):
            if isinstance(s,URIRef):evidence[s].add('subclass_subject')
            if isinstance(o,URIRef):evidence[o].add('subclass_object')
    # The original linker emits class candidates only; never relabel XSD
    # datatypes as classes. Keep RDF class references from the source as-is.
    return {str(s):sorted(v) for s,v in sorted(evidence.items(),key=lambda x:str(x[0]))
            if not str(s).startswith(str(XSD)) and (s,RDF.type,RDFS.Datatype) not in g}


def concepts_from_graph(g, inventory):
    from rdflib import URIRef, Namespace
    from rdflib.namespace import RDFS
    from ragtree.ontologies.loader import OntologyConcept
    skos=Namespace('http://www.w3.org/2004/02/skos/core#')
    concepts=[]
    for uri in inventory:
        s=URIRef(uri)
        labels=[str(x) for x in g.objects(s,RDFS.label)]+[str(x) for x in g.objects(s,skos.prefLabel)]
        # Preserve native fallback for explicit classes; for newly discoverable
        # implicit classes use a readable local name, derived from the URI only.
        fallback=uri.split('#')[-1]
        if 'explicit_owl_class' not in inventory[uri]:
            fallback=re.sub(r'(?<=[a-z])(?=[A-Z])',' ',uri.rsplit('/',1)[-1].rsplit('#',1)[-1])
        concepts.append(OntologyConcept(uri=uri,label=labels[0] if labels else fallback,description=next((str(x) for x in g.objects(s,RDFS.comment)),None),aliases=[str(x) for x in g.objects(s,skos.altLabel)]))
    return concepts


def local_api(port,path,body=None):
    class NoRedirect(request.HTTPRedirectHandler):
        def redirect_request(self,*a,**kw):raise RuntimeError('Unexpected redirect from localhost Ollama')
    req=request.Request(f'http://127.0.0.1:{port}/api/{path}',data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with request.build_opener(request.ProxyHandler({}),NoRedirect()).open(req,timeout=300) as res:return json.load(res)


def model_check(port,model):
    tags=local_api(port,'tags').get('models',[])
    wanted=model if ':' in model else model+':latest'
    found=[x for x in tags if x.get('name') in (model,wanted) or x.get('model') in (model,wanted)]
    if len(found)!=1 or not found[0].get('digest'):raise RuntimeError(f'Local embedding model {model!r} not installed or digest unavailable. Inspect ollama list; do not silently substitute a model.')
    return {'name':found[0].get('name') or found[0].get('model'),'digest':found[0]['digest']}


def run_dataset(a,ds,cfg,archive,model_info,embed):
    from rdflib import Graph
    from ragtree.ontologies.loader import OntologyIndex
    from ragtree.ontologies.linking import embedding as emb
    from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
    from ragtree.processing.rag.strategies.ograg_relations import OGRagRelationStrategy, OGRagParams
    onto=og.ONTO[ds]; ttl=og.ROOT/cfg['ontology'][onto]
    raw,linked,merged,alignment=audit.load_pop(ds,cfg)
    g=Graph().parse(str(ttl),format='turtle')
    inventory=class_inventory(g,implicit=(ds=='maven_ere'))
    concepts=concepts_from_graph(g,inventory)
    if not concepts:raise RuntimeError('No valid class candidates: '+ds)
    print('CLASS INVENTORY',ds,json.dumps([{'uri':c.uri,'label':c.label,'evidence':inventory[c.uri]} for c in concepts],ensure_ascii=False),flush=True)
    # Use the verified native cosine, top-k, threshold and links-v1 formatting.
    # Override only transport and CausalBank representation in this isolated process.
    emb.embed_text=embed
    class Linker(emb.EmbeddingOntologyLinker):
        def _build_entity_text_representation(self,doc,eid,ent):
            if ds=='causalbank':return repair.causalbank_text(doc,ent)
            return super()._build_entity_text_representation(doc,eid,ent)
    linker=Linker(ontology_index=OntologyIndex(concepts),backend='ollama',method='llm_embedding',ontology_key=onto)
    chosen=[(i,d) for i,d in raw if d.get('entities')][:a.sample]
    if len(chosen)!=a.sample:raise RuntimeError('Insufficient pilot rows')
    repaired=[];counts=C.Counter();hist=C.Counter();scores=[]
    for i,d in chosen:
        links=linker.link_document(d,top_k=3,min_score=0.3)
        items,_,_=audit.candidates(links)
        for eid,c in items:hist[c['concept_uri']]+=1;scores.append(c['score'])
        counts['docs']+=1;counts['entities']+=len(d['entities']);counts['linked_entities']+=len({e for e,c in items});counts['docs_with_links']+=bool(items)
        repaired.append((i,dict(d,ontology_links=links)))
        print(ds,'LINKED',len(repaired),'/',len(chosen),'entities',len(d['entities']),'linked',len({e for e,c in items}),flush=True)
    # Reuse actual historical retrieval settings and the namespace matcher
    # validated by the preceding full-population preflight.
    rc=cfg.get('ograg',{}).get('retrieval',{});p=OGRagParams(ontology_key=onto,ontology_ttl_path=ttl,linking_method='llm_embedding',top_k_entities=int(rc.get('top_k_entities',6)),max_ontology_lines=int(rc.get('max_ontology_lines',200)),include_labels=bool(rc.get('include_labels',True)),include_comments=bool(rc.get('include_comments',True)),include_types=bool(rc.get('include_types',True)))
    s=object.__new__(OGRagRelationStrategy);s.params=p;s._ttl_index=None;s._ensure_index()
    uris={u for _,d in repaired for u in s._collect_linked_uris(d)};patch=repair.expand_index(s._ttl_index,g,uris)
    gr=cfg.get('growlrag',{}).get('retrieval',{})
    r=SubOntologyRetriever(ontology_key=onto,graph=g,include_unrestricted_properties=bool(gr.get('include_unrestricted_properties',True)),max_properties=gr.get('max_properties'),max_classes=gr.get('max_classes'),pick=gr.get('pick','candidates'))
    examples=[]
    for i,d in repaired:
        t=time.monotonic();ctx=s._build_ontology_context(d);u=s._collect_linked_uris(d)
        nonempty=bool(u) and bool(ctx.strip()) and not ctx.startswith('(no ontology links') and not ctx.startswith('(ontology links found, but no TTL lines matched')
        f=r.retrieve(ontology_links=d['ontology_links'],method='llm_embedding',params={})
        counts['og_nonempty']+=bool(nonempty);counts['growl_nonempty']+=f.num_triples>0;counts['growl_with_properties']+=bool(f.properties)
        entry={'row_index':i,'document_id':og.did(d),'linked_uris':u,'og_context_lines':len(ctx.splitlines()) if nonempty else 0,'og_context_preview':ctx[:1200],'growl_classes':f.classes,'growl_properties':[x.uri for x in f.properties],'growl_triples':f.num_triples,'seconds':round(time.monotonic()-t,2)}
        examples.append(entry);print(ds,'RETRIEVAL',json.dumps(entry,ensure_ascii=False),flush=True)
    report={'dataset':ds,'archive_sha':archive,'script_sha':og.fhash(__file__),'repair_preflight_sha':og.fhash(repair.__file__),'ontology_sha':og.fhash(ttl),'alignment':alignment,'embedding_model':model_info,'embedding_transport':'local Ollama /api/embeddings CPU num_gpu=0','top_k':3,'min_score':0.3,'class_inventory':inventory,'counts':dict(counts),'candidate_histogram':dict(hist),'score_summary':{'min':min(scores),'max':max(scores),'mean':sum(scores)/len(scores)} if scores else {},'namespace_patch':patch,'examples':examples,'warning':'Nonempty retrieval does not demonstrate semantic usefulness. WordNet explicit classes are generic lexical categories. EventKG uses classes discoverable from existing schema statements.'}
    target=og.ROOT/'results/kbs_ontology_audit/relink_pilot'/ds/og.digest({k:report[k] for k in ('script_sha','archive_sha','ontology_sha','alignment','embedding_model','class_inventory')})[:16]/f'n{len(chosen)}'
    target.mkdir(parents=True,exist_ok=True)
    dest=target/'pilot_links.jsonl';tmp=dest.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8') as f:
        for i,d in repaired:f.write(json.dumps({'row_index':i,'row_sha':og.alignment(d),'document':d},ensure_ascii=False)+'\n')
    os.replace(tmp,dest);og.write(target/'report.json',report)
    print('RELINK PILOT COMPLETE',ds,json.dumps(dict(counts)),target/'report.json',flush=True)


def main():
    import yaml
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',default='causalbank,maven_ere');p.add_argument('--sample',type=int,default=5);p.add_argument('--ollama-port',type=int,default=11434);p.add_argument('--embedding-model',default=os.getenv('RAGTREE_LLM_EMBED_MODEL') or os.getenv('OLLAMA_EMBED_MODEL') or 'nomic-embed-text');a=p.parse_args()
    ds=a.datasets.split(',')
    if not 1<=a.sample<=50 or not 1<=a.ollama_port<=65535 or not ds or any(x not in ('causalbank','maven_ere') for x in ds) or len(set(ds))!=len(ds):p.error('Pilot only: sample 1–50, unique affected datasets')
    archive=og.verify();cfg=yaml.safe_load(og.read(og.ARCH/'configs/default.yaml'))
    model=model_check(a.ollama_port,a.embedding_model);print('LOCAL EMBEDDING MODEL',model,'CPU only; no generative or paid API calls',flush=True)
    @functools.lru_cache(maxsize=16384)
    def embed(text,backend=None):
        if backend not in (None,'ollama'):raise RuntimeError('Nonlocal backend denied')
        v=local_api(a.ollama_port,'embeddings',{'model':model['name'],'prompt':text,'options':{'num_gpu':0},'keep_alive':'5m'}).get('embedding')
        if not isinstance(v,list) or not v or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in v) or not any(v):raise RuntimeError('Invalid embedding')
        return v
    for d in ds:run_dataset(a,d,cfg,archive,model,embed)
    print('DONE; embedding cache',embed.cache_info(),flush=True)
if __name__=='__main__':main()
