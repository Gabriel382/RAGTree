"""Utilities for separate ontology-repaired benchmark conditions."""
import collections as C
import gc
import types
from pathlib import Path
import kbs_gemma_ograg_local as og
import kbs_ontology_repair_preflight as repair

AFFECTED={'causalbank','maven_ere'}

def linked_path(root,ds,cfg,archive):
    onto=og.ONTO[ds];raw=root/cfg['datasets']['preprocessed'][ds];ttl=root/cfg['ontology'][onto]
    if ds not in AFFECTED:
        return root/f'data/preprocessed/{ds}_olink_llm_embedding_onto_{onto}.jsonl',None
    base=root/'results/kbs_ontology_repaired_v1';path=base/'links'/f'{ds}.jsonl';mp=base/'links'/f'{ds}.manifest.json'
    m=og.load(mp);protocol=og.load(base/'relink'/ds/'protocol.json')
    expected={'archive_sha':archive,'links_sha':og.fhash(path),'raw_sha':og.fhash(raw),'ontology_sha':og.fhash(ttl),'protocol_sha':og.digest(protocol)}
    if any(m.get(k)!=v for k,v in expected.items()) or m['counts']['docs']!=og.SIZES[ds] or m['model'].get('digest')!='0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f':
        raise RuntimeError('Repaired link manifest mismatch '+ds)
    return path,og.fhash(mp)

def align_rows(rawpop,linkedpop,ds):
    """Use positional alignment when verified; otherwise refuse ambiguous duplicate matches."""
    keys=[og.alignment(d) for _,d in rawpop];lk=[og.alignment(d) for _,d in linkedpop]
    if keys==lk:ordered=[d for _,d in linkedpop]
    else:
        if C.Counter(keys)!=C.Counter(lk):raise RuntimeError('Raw/linked population mismatch '+ds)
        by=C.defaultdict(list)
        for k,(_,d) in zip(lk,linkedpop):by[k].append(d)
        for k,ds_ in by.items():
            if len({og.digest(d.get('ontology_links')) for d in ds_})>1:raise RuntimeError('Ambiguous reordered duplicate rows '+ds)
        ordered=[by[k][0] for k in keys]
    pop=[]
    for (i,d),l in zip(rawpop,ordered):
        links=l.get('ontology_links')
        if not isinstance(links,dict) or not isinstance(links.get('by_entity'),dict):raise RuntimeError('Missing v1 links '+ds)
        if not set(links['by_entity']).issubset(d.get('entities',{})):raise RuntimeError('Links target unknown entity IDs '+ds+' '+og.did(d))
        pop.append((i,dict(d,ontology_links=links)))
    return pop

def early_lines(index,uris,*,max_lines):
    # Native implementation first materializes all hit windows then takes the
    # first max_lines unique indices. Early return yields exactly the same order.
    picked=[];seen=set()
    for uri in uris:
        for idx in index._uri_to_hits.get(uri,[]):
            for j in range(max(0,idx-2),min(len(index._lines),idx+3)):
                if j not in seen:
                    seen.add(j);picked.append(index._lines[j])
                    if len(picked)>=max_lines:return picked
    return picked

def patch_og_index(shared,ttl,pop):
    from rdflib import Graph
    shared._ensure_index();idx=shared._ttl_index
    graph=Graph().parse(str(ttl),format='turtle')
    uris={u for _,d in pop for u in shared._collect_linked_uris(d)}
    stats=repair.expand_index(idx,graph,uris)
    idx.retrieve_for_uris=types.MethodType(early_lines,idx)
    del graph;gc.collect()
    # Full-population coverage from actual native context builder, with exact
    # order-sensitive URI tuple caching. No LLM calls here.
    contexts={};coverage=C.Counter()
    for _,d in pop:
        key=tuple(shared._collect_linked_uris(d));coverage['docs']+=1;coverage['with_links']+=bool(key)
        if key not in contexts:contexts[key]=shared._build_ontology_context(d)
        ctx=contexts[key];nonempty=bool(key) and bool(ctx.strip()) and not ctx.startswith('(no ontology links') and not ctx.startswith('(ontology links found, but no TTL lines matched')
        coverage['with_context']+=bool(nonempty);coverage['linked_but_no_context']+=bool(key) and not nonempty
    if coverage['linked_but_no_context'] or not coverage['with_context']:
        raise RuntimeError('Corrected OG-RAG coverage failed: '+str(dict(coverage)))
    print('CORRECTED OG-RAG FULL RETRIEVAL PREFLIGHT',stats,dict(coverage),flush=True)
    # Do not keep full population contexts in memory for inference; native
    # retrieval after early termination is inexpensive.
    return dict(coverage)

def optimize_growl(retr,graph):
    """Avoid an O(|G|) native property scan per document only when it is provably empty."""
    from rdflib import URIRef
    from rdflib.namespace import RDF,RDFS
    from ragtree.ontologies.retrieval import subontology as native
    if any(isinstance(s,URIRef) for p in (RDFS.domain,RDFS.range) for s in graph.subjects(p,None)):return False
    if retr.include_unrestricted_properties:
        if any(isinstance(s,URIRef) for s in graph.subjects(RDF.type,RDF.Property)):return False
        if any(isinstance(s,URIRef) and str(s).startswith(str(native.WDT)) for s in graph.subjects()):return False
    retr._select_properties=lambda **kwargs:[]
    return True
