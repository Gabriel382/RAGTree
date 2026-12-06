#!/usr/bin/env python3
"""Offline preflight for ontology retrieval corrections; no inference or embeddings.
Requires the existing kbs_gemma_ograg_local.py and kbs_ontology_retrieval_audit.py.
Does not alter source, data, ontologies, links, or existing benchmark checkpoints.
"""
import collections as C
import json, re
from pathlib import Path
import kbs_gemma_ograg_local as og
import kbs_ontology_retrieval_audit as audit

# Deliberately limited to QName matching for candidate URIs that occur in the
# parsed RDF graph. Preserve the native line/window ranking and filtering.
# Full RDF parsing establishes URI existence; this remains a line-based index,
# not a new graph-neighborhood retrieval algorithm.
def expand_index(index, graph, uris):
    present = audit.uri_presence(graph, set(uris))
    qnames = C.defaultdict(set)
    for prefix, ns in graph.namespaces():
        ns = str(ns)
        for uri in present:
            if uri.startswith(ns):
                local = uri[len(ns):]
                # Probe ordinary Turtle local names only; escaped names remain
                # unhandled and are reported by coverage, not silently guessed.
                if local and re.fullmatch(r'[\w][\w.\-]*', local):
                    qnames[f'{prefix or ""}:{local}'].add(uri)
    # Strip ordinary quoted strings, angle-bracket IRI tokens and comments
    # before checking QName tokens. A conservative line-level probe, not a
    # general Turtle lexer (multiline/escaped names require further checking).
    mask = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|<[^>]*>|#.*$')
    token = re.compile(r'(?<![\w:.\-])(?:[\w][\w.\-]*)?:[\w][\w.\-]*')
    additions = 0
    for i, line in enumerate(index._lines):
        if re.match(r'^\s*(?:@prefix\b|PREFIX\b|@base\b|BASE\b)', line, re.I):
            continue
        for m in token.finditer(mask.sub(' ', line)):
            for uri in qnames.get(m.group().rstrip('.'), ()):
                index._uri_to_hits.setdefault(uri, []).append(i)
                additions += 1
    for uri in present:
        if uri in index._uri_to_hits:
            index._uri_to_hits[uri] = sorted(set(index._uri_to_hits[uri]))
    return {'present_candidate_uris': len(present), 'qname_tokens': len(qnames), 'added_line_hits': additions}

def causalbank_text(doc, ent):
    mentions = ent.get('mentions') or []
    m = mentions[0] if mentions and isinstance(mentions[0], dict) else {}
    trigger = m.get('trigger_word') or m.get('text') or ent.get('lemma') or ''
    sid = m.get('sent_id', m.get('sentence_id'))
    sentences = doc.get('sentences') or []
    context = sentences[sid] if isinstance(sid, int) and 0 <= sid < len(sentences) else ''
    parts = []
    if trigger: parts.append(f'event trigger: {trigger}')
    if ent.get('type'): parts.append(f'event type: {ent["type"]}')
    if context: parts.append(f'context: {context}')
    return ' ; '.join(parts)

def emit(tag, value):
    print(tag, json.dumps(value, ensure_ascii=False, default=str), flush=True)

def ontology_inventory(g):
    from rdflib import URIRef
    from rdflib.namespace import RDF, RDFS, OWL, SKOS
    def describe(uri):
        return {'uri': str(uri), 'labels': [str(x) for x in list(g.objects(uri,RDFS.label))[:3]], 'types': sorted(str(x) for x in g.objects(uri,RDF.type))}
    cls = sorted(set(g.subjects(RDF.type,OWL.Class)), key=str)
    domains = sorted({o for _,_,o in g.triples((None,RDFS.domain,None)) if isinstance(o,URIRef)},key=str)
    ranges = sorted({o for _,_,o in g.triples((None,RDFS.range,None)) if isinstance(o,URIRef)},key=str)
    counts=C.Counter(str(o) for _,_,o in g.triples((None,RDF.type,None)))
    return {'triples':len(g),'explicit_classes':[describe(c) for c in cls[:40]],'explicit_class_count':len(cls),'domain_targets':[describe(c) for c in domains[:40]],'range_targets':[describe(c) for c in ranges[:40]],'type_counts':counts.most_common(20),'subclass_statements':sum(1 for _ in g.triples((None,RDFS.subClassOf,None))),'skos_concept_count':sum(1 for _ in g.subjects(RDF.type,SKOS.Concept))}

def main():
    import gc, yaml
    from rdflib import Graph
    og.verify()
    from ragtree.processing.rag.strategies.ograg_relations import OGRagRelationStrategy, OGRagParams
    cfg=yaml.safe_load(og.read(og.ARCH/'configs/default.yaml'))
    result={}
    for ds in ('eventstoryline','fincausal','docred_causal','causalbank','maven_ere'):
        print('\n===',ds,'===',flush=True)
        onto=og.ONTO[ds]; ttl=og.ROOT/cfg['ontology'][onto]
        raw,linked,merged,alignment=audit.load_pop(ds,cfg)
        g=Graph().parse(str(ttl),format='turtle')
        r={'ontology_sha':og.fhash(ttl),'alignment':alignment}
        if ds not in ('causalbank','maven_ere'):
            p=OGRagParams(ontology_key=onto,ontology_ttl_path=ttl,linking_method='llm_embedding',top_k_entities=6,max_ontology_lines=200,include_labels=True,include_comments=True,include_types=True)
            s=object.__new__(OGRagRelationStrategy);s.params=p;s._ttl_index=None;s._ensure_index()
            uris={u for _,d in linked for u in s._collect_linked_uris(d)}
            r['namespace_patch']=expand_index(s._ttl_index,g,uris)
            counts=C.Counter();examples=[]
            # Use already aligned row payloads rather than last-write-wins IDs.
            for _,d in linked:
                u=s._collect_linked_uris(d);ctx=s._build_ontology_context(d)
                hits=any(s._ttl_index._uri_to_hits.get(x) for x in u)
                nonempty=hits and ctx not in ('(no ontology links available for this document)','(ontology links found, but no TTL lines matched the linked URIs)') and bool(ctx.strip())
                counts['docs']+=1;counts['docs_with_links']+=bool(u);counts['docs_with_context']+=bool(nonempty);counts['docs_with_links_but_no_context']+=bool(u) and not nonempty
                if nonempty and len(examples)<3:examples.append({'id':og.did(d),'uris':u[:4],'context_preview':ctx[:650]})
            r['coverage']=dict(counts);r['examples']=examples
            emit('NAMESPACE + ROW-ALIGNMENT PROBE',r)
        else:
            r['inventory']=ontology_inventory(g)
            if ds=='causalbank':
                counts=C.Counter();examples=[]
                for _,d in raw:
                    for eid,e in (d.get('entities') or {}).items():
                        counts['entities']+=1
                        text=causalbank_text(d,e)
                        counts['with_corrected_text']+=bool(text.strip());counts['with_lemma']+=bool(e.get('lemma'))
                        if text and len(examples)<5:examples.append({'id':og.did(d),'entity':eid,'fields':sorted(e),'first_mention':(e.get('mentions') or [None])[0],'representation':text[:350]})
                r['entity_text_patch']=dict(counts);r['examples']=examples
                # Do not silently switch to another ontology, but show configured alternatives.
                r['configured_alternatives']={k:{'path':cfg['ontology'][k],'exists':(og.ROOT/cfg['ontology'][k]).is_file()} for k in ('wordnet','wordnetsynset','causalbank') if k in cfg['ontology']}
            emit('LINKING REPAIR PREFLIGHT',r)
        result[ds]=r
        del g,raw,linked,merged
        gc.collect()
    dest=og.ROOT/'results/kbs_ontology_audit/repair_preflight.json';og.write(dest,result)
    print('PREFLIGHT REPORT:',dest,'no LLM or embedding calls',flush=True)
if __name__=='__main__':main()
