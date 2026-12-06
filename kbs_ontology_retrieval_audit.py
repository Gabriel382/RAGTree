#!/usr/bin/env python3
"""Read-only audit of existing ontology retrieval. No LLM, embedding, or network calls.
Run in RAGTree root beside kbs_gemma_ograg_local.py. Writes only a new audit report.
"""
import argparse, collections as C, json, os, re, sys, time
from pathlib import Path
import kbs_gemma_ograg_local as og
ROOT=og.ROOT

def emit(label,obj):
    print(label,json.dumps(obj,ensure_ascii=False,default=str),flush=True)

def stream(path):
    with path.open(encoding='utf8') as f:
        for i,line in enumerate(x for x in f if x.strip()):
            yield i,json.loads(line)

def candidates(links):
    if not isinstance(links,dict):return [],{},'missing_or_invalid'
    by=links.get('by_entity')
    if isinstance(by,dict):
        kind='v1' if '_meta' in links else 'by_entity_no_meta'
    else:
        by={k:{'candidates':v} for k,v in links.items() if isinstance(v,list)}
        kind='legacy' if by else 'unknown_or_empty'
    items=[]
    for eid,payload in by.items():
        if isinstance(payload,dict):
            arr=payload.get('candidates')
            if isinstance(arr,list):items.extend((eid,x) for x in arr if isinstance(x,dict))
    return items,by,kind

def has_uri(item):return isinstance(item.get('concept_uri'),str) and bool(item['concept_uri'])

def original_linker_text(d,eid,ent):
    # Pure representation logic copied from the original embedding.py; no model client import.
    etype=ent.get('type') or '';mentions=ent.get('mentions') or []
    trigger='';sent_text=''
    if mentions:
        m0=mentions[0];trigger=m0.get('trigger_word') or '';sent_id=m0.get('sent_id')
        if isinstance(sent_id,int):
            sentences=d.get('sentences') or []
            if 0<=sent_id<len(sentences):sent_text=sentences[sent_id]
    parts=[]
    if trigger:parts.append(f'event trigger: {trigger}')
    if etype:parts.append(f'event type: {etype}')
    if sent_text:parts.append(f'context: {sent_text}')
    return ' ; '.join(parts)

def audit_links(pop):
    counts=C.Counter(); kinds=C.Counter(); formats=C.Counter(); meta=C.Counter(); samples=[]; uris=set()
    for _,d in pop:
        counts['docs']+=1
        links=d.get('ontology_links');items,by,kind=candidates(links);formats[kind]+=1
        ents=d.get('entities') or {};counts['entities']+=len(ents);counts['docs_with_entities']+=bool(ents)
        counts['docs_with_nonempty_by_entity']+=bool(by);counts['docs_with_candidates']+=bool(items)
        good=[(e,x) for e,x in items if has_uri(x)];counts['docs_with_candidate_uris']+=bool(good);counts['candidate_rows']+=len(items)
        linked_ids={e for e,x in good};counts['entities_with_candidate_uris']+=len(linked_ids & set(ents));counts['links_for_unknown_entity_ids']+=len(linked_ids-set(ents))
        counts['docs_with_class_or_datatype_candidates']+=any(str(x.get('target_kind') or 'class').lower()!='property' for _,x in good)
        for _,x in good:kinds[str(x.get('target_kind') or 'class')]+=1;uris.add(x['concept_uri'])
        for eid,ent in ents.items():
            if not isinstance(ent,dict):continue
            try:r=original_linker_text(d,eid,ent);counts['entities_with_linker_text']+=bool(r.strip())
            except Exception:counts['entity_representation_errors']+=1
        if isinstance(links,dict) and isinstance(links.get('_meta'),dict):
            m=links['_meta'];meta[json.dumps({k:m.get(k) for k in ('ontology_key','method','params')},sort_keys=True,default=str)]+=1
        if not good and len(samples)<3:
            samples.append({'id':og.did(d),'entity_count':len(ents),'links_top_keys':list(links)[:6] if isinstance(links,dict) else [],'by_entity_count':len(by),'first_entity':next(iter(ents),None)})
    return dict(counts=counts,link_formats=formats,target_kinds=kinds,metadata_counts=meta,distinct_candidate_uris=len(uris),empty_examples=samples),uris

def load_pop(ds,cfg):
    onto=og.ONTO[ds];raw=ROOT/cfg['datasets']['preprocessed'][ds];linked=ROOT/f'data/preprocessed/{ds}_olink_llm_embedding_onto_{onto}.jsonl'
    rawpop=[(i,d) for i,d in stream(raw) if ds!='docred_causal' or d.get('type')=='dev'];ids={og.did(d) for _,d in rawpop};linkpop=[];last={};dupes=C.Counter()
    for i,d in stream(linked):
        did=og.did(d)
        if ds!='docred_causal' or d.get('type')=='dev':linkpop.append((i,d))
        if did in ids and 'ontology_links' in d:last[did]=d['ontology_links'];dupes[did]+=1
    if len(rawpop)!=og.SIZES[ds] or len(linkpop)!=og.SIZES[ds]:raise RuntimeError(f'{ds}: unexpected populations {len(rawpop)}, {len(linkpop)}')
    if C.Counter(og.alignment(d) for _,d in rawpop)!=C.Counter(og.alignment(d) for _,d in linkpop):raise RuntimeError('Raw/linked mismatch '+ds)
    merged=[(i,dict(d,ontology_links=last[og.did(d)]) if og.did(d) in last else d) for i,d in rawpop]
    return rawpop,linkpop,merged,{'duplicate_link_ids':sum(n>1 for n in dupes.values()),'rows_with_link_payload_changed_by_id_merge':sum(og.digest(d.get('ontology_links'))!=og.digest(last.get(og.did(d))) for _,d in linkpop),'raw_file':str(raw),'linked_file':str(linked),'raw_sha256':og.fhash(raw),'linked_sha256':og.fhash(linked)}

def graph_stats(g):
    from rdflib import URIRef
    from rdflib.namespace import RDF,RDFS,OWL,SKOS
    return {'triples':len(g),'explicit_owl_class_uri_count':len({x for x in g.subjects(RDF.type,OWL.Class) if isinstance(x,URIRef)}),'explicit_owl_class_bnode_count':sum(not isinstance(x,URIRef) for x in g.subjects(RDF.type,OWL.Class)),'rdfs_class_uri_count':len({x for x in g.subjects(RDF.type,RDFS.Class) if isinstance(x,URIRef)}),'skos_concept_uri_count':len({x for x in g.subjects(RDF.type,SKOS.Concept) if isinstance(x,URIRef)}),'domain_statements':sum(1 for _ in g.triples((None,RDFS.domain,None))),'range_statements':sum(1 for _ in g.triples((None,RDFS.range,None)))}

def uri_presence(g,uris):
    from rdflib import URIRef
    return {u for u in uris if any(next(g.triples(pattern),None) is not None for pattern in ((URIRef(u),None,None),(None,URIRef(u),None),(None,None,URIRef(u))))}

def audit_dataset(ds,cfg,probe):
    from rdflib import Graph
    from ragtree.ontologies.retrieval.subontology import SubOntologyRetriever
    from ragtree.processing.rag.strategies.ograg_relations import OGRagRelationStrategy,OGRagParams
    onto=og.ONTO[ds];ttl=ROOT/cfg['ontology'][onto];print('\n===',ds,'===',flush=True)
    raw,linked,merged,align=load_pop(ds,cfg)
    ls,lu=audit_links(linked);ms,mu=audit_links(merged)
    emit('LINKED ROW COVERAGE',ls);emit('OG DOC-ID MERGE COVERAGE',ms);emit('ALIGNMENT',align)
    # Parse real RDF, separately from original text index, to distinguish URI absence and syntax mismatch.
    t=time.monotonic();g=Graph();g.parse(str(ttl),format='turtle');gs=graph_stats(g);gs.update(path=str(ttl),sha256=og.fhash(ttl),parse_seconds=round(time.monotonic()-t,2));emit('ONTOLOGY',gs)
    present=uri_presence(g,lu|mu)
    rc=cfg.get('ograg',{}).get('retrieval',{})
    params=OGRagParams(ontology_key=onto,ontology_ttl_path=ttl,linking_method='llm_embedding',top_k_entities=int(rc.get('top_k_entities',6)),max_ontology_lines=int(rc.get('max_ontology_lines',200)),include_labels=bool(rc.get('include_labels',True)),include_comments=bool(rc.get('include_comments',True)),include_types=bool(rc.get('include_types',True)))
    # Pure retrieval functions: bypass constructor/client, but call the original native methods.
    s=object.__new__(OGRagRelationStrategy);s.params=params;s._ttl_index=None;s._ensure_index();idx=s._ttl_index
    counts=C.Counter();uri_counts=C.Counter();examples=[];seen=set()
    for _,d in merged:
        u=s._collect_linked_uris(d);hit=[x for x in u if x in idx._uri_to_hits];real=[x for x in u if x in present]
        counts['docs']+=1;counts['docs_with_native_uris']+=bool(u);counts['docs_with_original_text_hits']+=bool(hit);counts['docs_with_RDF_present_uris']+=bool(real);counts['docs_with_RDF_URI_but_no_text_hit']+=bool(real) and not hit;counts['docs_with_links_but_no_RDF_URI']+=bool(u) and not real
        for x in u:
            if x in seen:continue
            seen.add(x);uri_counts['distinct_native_uris']+=1;uri_counts['RDF_present']+=x in present;uri_counts['original_angle_URI_index_present']+=x in idx._uri_to_hits
            if x in present and x not in idx._uri_to_hits and len(examples)<6:
                # Only report qname if it is literally present in the real TTL; namespace expansion itself is not evidence of serialization.
                qname=None
                try:
                    p,ns,local=g.compute_qname(x,generate=False);qname=f'{p}:{local}'
                except Exception:pass
                examples.append({'uri':x,'qname':qname,'qname_literal_seen_in_TTL':bool(qname and any(re.search(r'(?<![\w-])'+re.escape(qname)+r'(?![\w.-])',line) for line in idx._lines))})
    native_probe=[]
    # First eligible rows, matching native OG pilot selection (excluding demonstration IDs).
    for _,d in [(i,d) for i,d in merged if og.did(d) not in set(og.SHOT_IDS[ds]) and d.get('entities') and any(d['relations'].values())][:probe]:
        ctx=s._build_ontology_context(d);native_probe.append({'id':og.did(d),'linked_uris':len(s._collect_linked_uris(d)),'context_lines':0 if ctx.startswith('(no ontology links') or ctx.startswith('(ontology links found') else len(ctx.splitlines()),'context_preview':ctx[:350]})
    result={'links':ls,'merged_links':ms,'alignment':align,'ontology':gs,'ograg_full_population':counts,'ograg_distinct_uris':uri_counts,'RDF_vs_text_examples':examples,'ograg_native_probe':native_probe}
    emit('OGRAG FULL POPULATION',counts);emit('URI MATCH DIAGNOSTIC',uri_counts);emit('PREFIX EXAMPLES',examples);emit('NATIVE OGRAG PROBE',native_probe)
    if ds in ('causalbank','maven_ere'):
        rc=cfg.get('growlrag',{}).get('retrieval',{});r=SubOntologyRetriever(ontology_key=onto,graph=g,include_unrestricted_properties=bool(rc.get('include_unrestricted_properties',True)),max_properties=rc.get('max_properties'),max_classes=rc.get('max_classes'),pick=rc.get('pick','candidates'))
        checks=[]
        for _,d in [(i,d) for i,d in linked if d.get('entities') and any(d['relations'].values())][:probe]:
            links=d.get('ontology_links') or {}
            frag=r.retrieve(ontology_links=links,method='llm_embedding',params={})
            checks.append({'id':og.did(d),'classes':len(frag.classes),'datatypes':len(frag.datatypes),'properties':len(frag.properties),'triples':frag.num_triples,'class_uris_present_in_graph':len(uri_presence(g,set(frag.classes)))})
        result['growlrag_native_probe']=checks;emit('GROWLRAG NATIVE PROBE',checks)
    return result,(raw,linked,merged) if ds=='docred_causal' else None

def alias_map(obj,labels):
    out=dict(obj);aliases=C.defaultdict(list);counts=C.Counter()
    for key in labels:
        m=re.fullmatch(r'(P\d+)\s*:\s*.+',key)
        if m:aliases[m.group(1)].append(key)
    for key,val in obj.items():
        if not isinstance(val,list) or not val:continue
        if key in labels:counts['exact_nonempty_keys']+=1;continue
        if len(aliases.get(key,[]))==1 and key not in labels:
            canonical=aliases[key][0];existing=out.get(canonical,[])
            if isinstance(existing,list):out[canonical]=existing+val;out.pop(key,None);counts['mapped_nonempty_keys']+=1;counts['mapped_raw_pairs']+=len(val);continue
        counts['unmapped_nonempty_keys']+=1
    return out,counts

def docred_audit(pops):
    from ragtree.processing.rag.strategies.ograg_relations import OGRagRelationStrategy
    from ragtree.processing.rag.strategies.growlrag_relations import GrowlRagRelationStrategy
    from ragtree.processing.rag.strategies.chunk_orag_relations import ChunkORAGRelationStrategy
    from ragtree.evaluation.relations.metrics import RelationEvalAggregator
    output={};base=ROOT/'results/kbs_gemma_local_v1'
    for method,folder,cls,pop in [('ograg','ograg_3shot_native',OGRagRelationStrategy,pops[2]),('growlrag','growlrag_3shot_native',GrowlRagRelationStrategy,pops[1]),('chunk_orag','chunk_orag_3shot_native',ChunkORAGRelationStrategy,pops[0])]:
        target=base/folder/'out4096/docred_causal';lookup=dict(pop);stats=C.Counter();agg=RelationEvalAggregator(ignore_labels={'null'});aa=RelationEvalAggregator(ignore_labels={'null'});s=object.__new__(cls)
        # Use stored exact allowed labels. Never infer additional labels from gold for alias correction.
        for rp in sorted(target.glob('rows/*/record.json')):
            rec=og.load(rp);d=lookup.get(rec.get('index'))
            if d is None or rec.get('document_id')!=og.did(d) or rec.get('row_sha')!=og.digest(d):stats['identity_mismatch']+=1;continue
            cp=rp.parent/'call.json';qp=rp.parent/'request.json'
            if not cp.is_file() or not qp.is_file():stats['missing_saved_request_or_call']+=1;continue
            call=og.load(cp);req=og.load(qp);labels=req.get('labels');body=req.get('request')
            if not isinstance(labels,list) or req.get('row_sha')!=rec['row_sha'] or rec.get('protocol_sha')!=req.get('protocol_sha') or call.get('protocol_sha')!=req.get('protocol_sha') or call.get('request')!=body or req.get('request_sha')!=og.digest(body) or call.get('request_sha')!=req.get('request_sha'):stats['request_identity_mismatch']+=1;continue
            answer=(call['response']['choices'][0].get('message') or {}).get('content') or '';obj=s._extract_json_object(answer);pred=rec['pred_relations'];corrected=pred
            if isinstance(obj,dict):
                mapped,cnt=alias_map(obj,labels);stats.update(cnt)
                # Check that archived native parser reproduces saved prediction before applying alias mapping.
                replay=s._normalize_relation_dict(s._normalize_pred_endpoints_to_entity_ids(d,obj,labels,keep_debug=method!='growlrag'),labels)
                if replay!=pred:stats['native_replay_mismatch']+=1;continue
                corrected=s._normalize_relation_dict(s._normalize_pred_endpoints_to_entity_ids(d,mapped,labels,keep_debug=method!='growlrag'),labels)
            else:stats['parse_failed']+=1
            agg.update(gold_relations=d['relations'],pred_relations=pred);aa.update(gold_relations=d['relations'],pred_relations=corrected);stats['verified_rows']+=1
        out={'counts':stats,'native_micro':agg.compute_metrics()['micro'] if stats['verified_rows'] else None,'alias_micro':aa.compute_metrics()['micro'] if stats['verified_rows'] else None};output[method]=out;emit('DOCRED CACHED LABEL AUDIT '+method,out)
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--probe',type=int,default=5);p.add_argument('--datasets',default='all');p.add_argument('--output',default='results/kbs_ontology_audit/retrieval_audit.json');a=p.parse_args()
    if a.probe<1:p.error('probe must be positive')
    if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run in repository root '+str(ROOT))
    datasets=list(og.SIZES) if a.datasets=='all' else a.datasets.split(',')
    if any(x not in og.SIZES for x in datasets):p.error('unknown dataset')
    archive=og.verify();import yaml
    cfg=yaml.safe_load((og.ARCH/'configs/default.yaml').read_text());report={'archive_sha':archive,'audit_script_sha':og.fhash(__file__),'datasets':{},'errors':{},'policy':'read-only; no inference; full-population URI coverage; small native retrieval probe; no source/checkpoint modifications'}
    out=Path(a.output);out=out if out.is_absolute() else ROOT/out
    if out.exists():raise RuntimeError('Audit report already exists; choose a fresh --output path')
    for ds in datasets:
        try:
            data,pops=audit_dataset(ds,cfg,a.probe);report['datasets'][ds]=data
            if pops is not None:
                try:report['docred_cached_label_audit']=docred_audit(pops)
                except Exception as e:report['errors']['docred_cached_label_audit']=repr(e);emit('DOCRED LABEL AUDIT ERROR',repr(e))
        except Exception as e:report['errors'][ds]=repr(e);emit('AUDIT ERROR '+ds,repr(e))
        og.write(out,report)
    print('AUDIT REPORT:',out,'errors=',len(report['errors']),flush=True)
    if report['errors']:sys.exit(1)
if __name__=='__main__':main()
