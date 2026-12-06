"""BYOKG context budget adapter; no changes to historical strategy or shared KG transport."""
import copy,json,re,time
from urllib import request,error
from collections import Counter
from kbs_gemma_kg_support import MODEL, PORT, NoRedirect, diagnostics as native_diagnostics

INPUT_LIMIT=32768-4096

def count_tokens(messages):
    body=dict(model=MODEL,messages=messages,add_generation_prompt=True,
              add_special_tokens=False,chat_template_kwargs={'enable_thinking':False})
    req=request.Request(f'http://127.0.0.1:{PORT}/tokenize',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer dummy'})
    for i in range(4):
        try:
            with request.build_opener(request.ProxyHandler({}),NoRedirect()).open(req,timeout=180) as resp:
                d=json.load(resp)
            n=d.get('count');ids=d.get('tokens')
            if not isinstance(n,int) or n<1 or (isinstance(ids,list) and len(ids)!=n):raise RuntimeError('Invalid /tokenize response')
            return n
        except error.HTTPError as ex:
            detail=ex.read(4000).decode(errors='replace')
            # Some vLLM versions reject overlong inputs even for tokenization.
            if ex.code==400 and ('context length' in detail.lower() or 'input tokens' in detail.lower()) and re.search(r'3276[89]|32768',detail):
                return 32769  # lower bound; used only to force reduction, not claimed exact
            if ex.code not in (408,429,500,502,503,504) or i==3:raise RuntimeError(f'/tokenize HTTP {ex.code}: {detail}') from ex
        except (OSError,TimeoutError):
            if i==3:raise
        time.sleep(2**i)
    raise RuntimeError('Tokenizer retries exhausted')

def fit_three_shot(strategy,determine,shots,doc,allowed,cleaned_gold):
    contexts=[(d,determine(d,None)) for _,d in shots]+[(doc,allowed)]
    if len(contexts)!=4:raise RuntimeError('Require exactly three demonstrations')
    frags=[strategy.retriever.retrieve(d,rel_types=labels) for d,labels in contexts]
    original_counts=[len(f.triples) for f in frags]
    def build(cap):
        messages=[{'role':'system','content':strategy.llm_config.system_prompt}];used=[]
        for i,((d,labels),f) in enumerate(zip(contexts,frags)):
            sub=copy.copy(f);sub.triples=list(f.triples[:cap]);used.append(sub)
            m=strategy._build_messages(d,labels,sub)
            if len(m)!=2 or m[0]['role']!='system' or m[1]['role']!='user':raise RuntimeError('Native BYOKG prompt contract mismatch')
            messages.append(m[1])
            if i<3:messages.append({'role':'assistant','content':json.dumps(cleaned_gold(d.get('relations'),labels),ensure_ascii=False)})
        return messages,used,count_tokens(messages)
    high=max(original_counts,default=0);m,used,n=build(high);original_n=n
    if n>INPUT_LIMIT:
        m0,u0,n0=build(0)
        if n0>INPUT_LIMIT:
            raise RuntimeError(f'BYOKG irreducible context overflow: document + all 3 labeled demos without triples: {n0} tokens (limit {INPUT_LIMIT}); doc={doc.get("document_id")!r}. No document discarded; stop for explicit protocol decision.')
        low=0;best=(m0,u0,n0,0)
        # Shared prefix cap on all four fragments; preserves native triple ordering.
        while high-low>1:
            mid=(low+high)//2;candidate=build(mid)
            if candidate[2]<=INPUT_LIMIT:
                low=mid;best=(*candidate,mid)
            else:high=mid
        m,used,n,cap=best
    else:cap=high
    actual=[len(f.triples) for f in used]
    audit=dict(input_limit=INPUT_LIMIT,output_reserved=4096,original_prompt_tokens_or_lower_bound=original_n,
               fitted_prompt_tokens=n,original_triples=original_counts,used_triples=actual,shared_cap=cap,
               reduced=actual!=original_counts)
    return m,used[-1],audit

def verify_usage(usage,audit):
    n=(usage or {}).get('prompt_tokens')
    if not isinstance(n,int) or n>INPUT_LIMIT or n!=audit['fitted_prompt_tokens']:
        raise RuntimeError(f'Generation/tokenize mismatch: {n} vs {audit["fitted_prompt_tokens"]}; refusing incompatible checkpoint')

def diagnostics(out,population,forbidden):
    result=native_diagnostics(out,population,forbidden);c=Counter();max_n=0
    for rid,d in population:
        r=json.loads((out/'records'/(rid+'.json')).read_text(encoding='utf8'));b=r['context_budget'];c['budget_reduced_docs']+=b['reduced'];c['native_target_triples']+=b['original_triples'][-1];c['supplied_target_triples']+=b['used_triples'][-1];c['target_context_removed_docs']+=b['original_triples'][-1]>0 and b['used_triples'][-1]==0;c['native_demo_triples']+=sum(b['original_triples'][:3]);c['supplied_demo_triples']+=sum(b['used_triples'][:3]);max_n=max(max_n,b['fitted_prompt_tokens'])
    c['max_fitted_prompt_tokens']=max_n;result.update(c);print('BYOKG CONTEXT BUDGET DIAGNOSTICS:',json.dumps(dict(c)),flush=True);return result
