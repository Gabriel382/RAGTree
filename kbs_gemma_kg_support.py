"""Local-only transport and read-only evidence diagnostics for archived KG runners."""
import json, time
from urllib import request, error
from collections import Counter
from pathlib import Path
MODEL='RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic'
PORT=8001

class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError('Refused redirect from loopback server')

def api(path,body=None,timeout=900):
    req=request.Request(f'http://127.0.0.1:{PORT}/v1/{path}',data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer dummy'})
    with request.build_opener(request.ProxyHandler({}),NoRedirect()).open(req,timeout=timeout) as response:
        return json.load(response)

def model_check():
    found=[m for m in api('models').get('data',[]) if m.get('id')==MODEL]
    if len(found)!=1 or found[0].get('max_model_len')!=32768:raise RuntimeError('Expected exact local Gemma model and 32768 context')
    print('LOCAL MODEL VERIFIED:',found[0],'; no paid API',flush=True)
    return found[0]

class LocalGemma:
    def __init__(self,args):
        self.args=args
        if args.temperature!=0.0 or args.max_tokens!=4096 or args.reasoning_effort is not None:raise RuntimeError('Use fixed Gemma protocol: temperature 0, cap 4096, thinking disabled')
        model_check()
    def chat(self,messages):
        body=dict(model=MODEL,messages=messages,temperature=0.0,max_tokens=4096,chat_template_kwargs={'enable_thinking':False})
        for attempt in range(self.args.retries+1):
            try:
                payload=api('chat/completions',body,self.args.timeout)
                choice=payload['choices'][0];msg=choice['message'];answer=msg.get('content') or ''
                if not isinstance(answer,str):raise RuntimeError('Unexpected response content type')
                if payload.get('model')!=MODEL:raise RuntimeError('Unexpected served model')
                return answer,choice.get('finish_reason'),payload.get('usage'),payload,body
            except error.HTTPError as ex:
                detail=ex.read(2000).decode(errors='replace')
                if ex.code not in (408,429,500,502,503,504) or attempt==self.args.retries:raise RuntimeError(f'Local HTTP {ex.code}: {detail}') from ex
            except (OSError,TimeoutError):
                if attempt==self.args.retries:raise
            time.sleep(min(20,2**attempt))
        raise RuntimeError('Unreachable retry state')

def native_valid(strategy,answer):
    return isinstance(strategy._extract_json_object(answer),dict)

def evidence_count(rec):
    if 'kg_fragment' in rec:return len(rec['kg_fragment']['triples'])
    r=rec['retrieval']
    if 'retrieved_triples' in r:return len(r['retrieved_triples']['triples'])
    return len(r['retrieved_sentences'])

def diagnostics(out,population,forbidden):
    c=Counter()
    for rid,d in population:
        rec=json.loads((out/'records'/(rid+'.json')).read_text(encoding='utf8'))
        n=evidence_count(rec);answer=rec.get('raw_answer','');did=str(d.get('document_id') or d.get('id') or '')
        c['docs']+=1;c['docs_with_entities']+=bool(d.get('entities'));c['nonempty_context']+=n>0;c['retrieved_items']+=n;c['native_json_valid']+=bool(rec['native_json_valid']);c['native_json_invalid']+=not rec['native_json_valid'];c['truncated']+=rec.get('finish_reason')=='length'
        if did not in forbidden:c['outside_source_and_demos']+=1;c['outside_source_and_demos_nonempty']+=n>0
        try:c['bare_json_valid']+=isinstance(json.loads(answer),dict)
        except (ValueError,TypeError):pass
    print('KG RETRIEVAL + JSON DIAGNOSTICS:',json.dumps(dict(c)),flush=True)
    return dict(c)

def audit_population(name,population,retrieve,forbidden):
    """Audit all native KG fragments; no generation, no graph change."""
    c=Counter()
    for _,d in population:
        n=len(retrieve(d).to_dict()['triples']);did=str(d.get('document_id') or d.get('id') or '')
        c['docs']+=1;c['nonempty_context']+=n>0;c['retrieved_triples']+=n;c['docs_with_entities']+=bool(d.get('entities'))
        if did not in forbidden:c['outside_source_and_demos']+=1;c['outside_source_and_demos_nonempty']+=n>0
    print('FULL NATIVE KG RETRIEVAL AUDIT:',name,json.dumps(dict(c)),flush=True)
    return dict(c)
