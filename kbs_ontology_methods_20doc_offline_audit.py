#!/usr/bin/env python3
"""READ-ONLY diagnostic for completed OG-RAG / Chunk-O-RAG 3-shot checkpoints.

Measures demonstration overlap contribution, duplicate shot IDs, and raw-answer
vs normalized OG-RAG DocRED relations. No model, ontology or API is loaded.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from kbs_original_ontology_methods_3shot_openrouter import (
    DATASETS, OUTPUT, load_rows, read_json,
)


def triples(rel):
    if not isinstance(rel, dict): return set()
    return {(str(label), pair[0], pair[1])
            for label, pairs in rel.items() if label != 'null' and isinstance(pairs, list)
            for pair in pairs if isinstance(pair, (list, tuple)) and len(pair) == 2
            and isinstance(pair[0], str) and isinstance(pair[1], str)}


def counts(rows):
    tp = fp = fn = 0
    for gold, pred in rows:
        g, p = triples(gold), triples(pred)
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    return tp, fp, fn


def format_score(n):
    tp,fp,fn=n
    return f'F1={100*(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0:.4f}% TP={tp} FP={fp} FN={fn}'


def parse_raw(s):
    if not isinstance(s,str): return None
    s=s.strip()
    s=re.sub(r'^```(?:json)?\s*', '', s, flags=re.I)
    s=re.sub(r'\s*```$', '', s)
    try:
        v=json.loads(s)
        return v if isinstance(v, dict) else None
    except Exception: pass
    m=re.search(r'\{.*\}', s, re.S)
    if m:
        try:
            v=json.loads(m.group(0))
            return v if isinstance(v, dict) else None
        except Exception: pass
    return None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--config',type=Path,default=Path('kbs_original_ontology_methods_default.yaml'))
    ap.add_argument('--sample',type=int,default=20)
    a=ap.parse_args()
    repo=a.repo.resolve()
    config_path=a.config if a.config.is_absolute() else repo/a.config
    from ragtree.core.config import load_config
    cfg=load_config(config_path)
    root=repo/OUTPUT
    print('READ-ONLY 3-SHOT CHECKPOINT AUDIT. No API calls, no writes.')
    overall_docred=Counter()
    for ds in DATASETS:
        name=ds['name']
        path=Path(cfg['datasets']['preprocessed'][name])
        if not path.is_absolute():path=repo/path
        raw_rows=load_rows(path)
        population=[(rid,doc) for rid,doc in raw_rows
                    if ds['split']=='all' or doc.get('type')==ds['split']]
        selected=population[:a.sample]
        print(f'\n=== {name} ({len(selected)} selected rows) ===')
        for method in ('ograg','chunk_orag'):
            out=root/name/method/'preferred'/'original_generation'
            manifest=out/'manifest.json'
            if not manifest.is_file():
                print(f'  {method}: no checkpoint; SKIP');continue
            meta=read_json(manifest)
            shot_rows=set(meta['shot_row_ids'])
            ids={rid:doc for rid,doc in raw_rows}
            shots=[ids.get(rid,{}) for rid in meta['shot_row_ids']]
            doc_ids=[s.get('document_id') or s.get('id') for s in shots]
            print(f'  {method} examples: {len(shots)} rows; '+
                  f'{len({x for x in doc_ids if x is not None})} distinct document IDs')
            print(f'    shot document IDs: {doc_ids}')
            data=[];overlap_data=[];non_overlap_data=[]
            missing=[]
            raw_pairs=Counter()
            shape=Counter()
            postprocess_zero_nonempty_raw=0
            parse_fail=0
            wrong_key_rows=0
            show=[]
            for rid,doc in selected:
                recfile=out/'records'/(rid+'.json')
                if not recfile.is_file():missing.append(rid);continue
                r=read_json(recfile)
                gold=doc.get('relations') or {}
                pred=r.get('pred_relations') or {}
                pair=(gold,pred)
                data.append(pair)
                if rid in shot_rows:overlap_data.append(pair)
                else:non_overlap_data.append(pair)
                if name=='docred_causal' and method=='ograg':
                    ents=doc.get('entities')
                    shape[type(ents).__name__]+=1
                    raw=parse_raw(r.get('response_text',''))
                    if raw is None:parse_fail+=1
                    else:
                        rawpair=sum(len(pairs) for pairs in raw.values() if isinstance(pairs,list))
                        raw_pairs['total_raw_pairs']+=rawpair
                        raw_pairs['documents_with_raw_pairs']+=int(rawpair>0)
                        normalized=len(triples(pred))
                        raw_pairs['normalized_pairs']+=normalized
                        if rawpair and not normalized:postprocess_zero_nonempty_raw+=1
                        rt=set(r.get('relation_types') or [])
                        extra=set(raw)-rt
                        if extra:wrong_key_rows+=1
                        if len(show)<5:
                            show.append((rid,rawpair,normalized,list(raw)[:6],list(rt)[:6],
                                         (r.get('response_text') or '')[:140].replace('\n',' ')))
            print(f'    available checkpoint records: {len(data)}/{len(selected)}; missing={len(missing)}')
            if missing:
                print('    missing first:',missing[:4]);continue
            print('    all           :',format_score(counts(data)))
            print(f'    overlap={len(overlap_data):2d}    :',format_score(counts(overlap_data)))
            print(f'    non-overlap={len(non_overlap_data):2d}:',format_score(counts(non_overlap_data)))
            if name=='docred_causal' and method=='ograg':
                print('    DOCRED OG raw-vs-postprocess: entity shapes=',dict(shape),
                      'raw parse failures=',parse_fail)
                print('    raw counts=',dict(raw_pairs),
                      'raw nonempty but normalized zero docs=',postprocess_zero_nonempty_raw,
                      'rows with keys outside allowed schema=',wrong_key_rows)
                print('    first five raw examples (ID, rawPairs, normalizedPairs, rawKeys, allowedKeys, beginning):')
                for row in show:print('     ',row)
            if not shot_rows:
                print('    WARNING: missing shot rows')
    print('\nAUDIT COMPLETE. The diagnostic did not modify any result files.')


if __name__=='__main__':
    main()
