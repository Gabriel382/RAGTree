#!/usr/bin/env python3
"""Local-only adapter for the already installed GPT-OSS Simple/ARAG launcher.
Preserves its original native retrieval, three-shot construction and evaluation.
Separate result root; original source is never edited. No paid LLM calls.
"""
import argparse, ast, functools, hashlib, io, ipaddress, json, os, socket, sys, time, uuid, fcntl, types
from pathlib import Path
from urllib import request, error, parse

ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT/'kbs_original_agentic_3shot_openrouter.py'
MODEL='RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic'
BASE='http://127.0.0.1:8001/v1'
OUT=ROOT/'results/kbs_gemma_local_v1/agentic_3shot_native_v2/out4096'
OLD='openai/gpt-oss-20b'
DATASETS='eventstoryline,fincausal,docred_causal,causalbank,maven_ere'
WIKI={'en.wikipedia.org','www.wikidata.org'}

def sha(b):return hashlib.sha256(b).hexdigest()
def atomic(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');os.replace(t,p)

EXPECTED_ORIGINAL_SHA='b84a9c434b345c8e023bc34476381d5b1c09608365383b4e48fbe5690a84e136'

def local_run(func):
    """Keep archived model checks and preparation unchanged. Change model
    constants only during execution of the already prepared experiment.
    The loopback transport independently enforces the actual Gemma model.
    """
    @functools.wraps(func)
    def wrapped(*args,**kwargs):
        g=func.__globals__
        swaps={k:v for k,v in g.items() if isinstance(v,str) and v in (OLD,'openrouter/'+OLD)}
        try:
            for k,v in swaps.items():g[k]=v.replace(OLD,MODEL)
            if swaps:print('LOCAL RUN MODEL CONSTANTS:',sorted(swaps),flush=True)
            return func(*args,**kwargs)
        finally:
            g.update(swaps)
    return wrapped

def transform(src):
    # Never substitute model strings in historical prepare(), validation, or
    # archive configuration. They must continue to refer to historical GPT-OSS.
    if 'original_agentic_3shot_v1' not in src or 'kbs_provider_ab' not in src or OLD not in src:
        raise RuntimeError('Unrecognized original launcher: expected historical model/result-root literals. No execution.')
    s=src.replace('kbs_provider_ab','kbs_gemma_local_v1').replace('original_agentic_3shot_v1','agentic_3shot_native_v2/out4096')
    t=ast.parse(s)
    prepare=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='prepare']
    run=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='run']
    if len(prepare)!=1 or len(run)!=1 or run[0].decorator_list:
        raise RuntimeError('Unexpected original prepare/run structure; no execution')
    checks=[n for n in ast.walk(prepare[0]) if isinstance(n,ast.Raise) and 'Unexpected historical model' in (ast.get_source_segment(s,n) or '')]
    if len(checks)!=1:raise RuntimeError('Expected exactly one historical model check in prepare; no execution')
    print('HISTORICAL MODEL VALIDATION PRESERVED:',ast.get_source_segment(s,checks[0]),flush=True)
    # Insert a decorator without rewriting the native function bodies.
    lines=s.splitlines(keepends=True)
    lines.insert(run[0].lineno-1,'@_local_run_adapter\n')
    s=''.join(lines);ast.parse(s)
    return s

class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k):raise RuntimeError('Unexpected HTTP redirect from local vLLM')

# Construct a direct local opener before interception, with no inherited proxy.
local_opener=request.build_opener(request.ProxyHandler({}),NoRedirect())
original_open=request.OpenerDirector.open

def local_api(path,body=None,timeout=900):
    q=request.Request(BASE+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer local-only'})
    try:
        with original_open(local_opener,q,timeout=timeout) as r:return r.status,r.read(),dict(r.headers)
    except error.HTTPError as e:return e.code,e.read(),dict(e.headers)

def model_check():
    code,raw,_=local_api('/models');d=json.loads(raw)
    models=[x for x in d.get('data',[]) if x.get('id')==MODEL]
    if code!=200 or len(models)!=1 or models[0].get('max_model_len')!=32768:
        raise RuntimeError('Expected local Gemma FP8 with 32768 context at port 8001')
    return {k:models[0].get(k) for k in ('id','root','parent','max_model_len')}

def payload(raw):
    if isinstance(raw,(str,bytes,bytearray)):raw=json.loads(raw)
    if not isinstance(raw,dict) or not isinstance(raw.get('messages'),list) or not raw['messages']:
        raise RuntimeError('Unsupported original completion request')
    if raw.get('stream') or raw.get('tools') or raw.get('functions') or raw.get('n',1)!=1:
        raise RuntimeError('Unexpected generation contract; refusing silent protocol change')
    return dict(model=MODEL,messages=raw['messages'],temperature=0.0,max_tokens=4096,chat_template_kwargs={'enable_thinking':False})

def complete(raw):
    body=payload(raw);start=time.monotonic();code,content,headers=local_api('/chat/completions',body)
    if code==200:
        d=json.loads(content)
        if d.get('model')!=MODEL or not isinstance(d.get('choices'),list) or not d['choices']:
            raise RuntimeError('Unexpected local completion response')
        usage=d.get('usage')
        if not isinstance(usage,dict):raise RuntimeError('Local completion missing token usage')
        if usage.get('prompt_tokens',0)+4096>32768:
            raise RuntimeError('Local prompt exceeds fixed input budget')
        # OpenRouter compatibility fields, with the actual served model and zero API cost.
        usage['cost']=0.0;d['provider']='local-vllm';d['gemma_local_request']=body
        content=json.dumps(d,ensure_ascii=False).encode()
    else:
        print('LOCAL GENERATION HTTP',code,content[:1200].decode(errors='replace'),flush=True)
    # Record actual transport separately; no remote credentials or remote request bodies.
    trace={'endpoint':BASE+'/chat/completions','request':body,'status':code,'seconds':time.monotonic()-start,'response':json.loads(content)}
    atomic(OUT/'local_transport'/f'{uuid.uuid4().hex}.json',trace)
    return code,content,{'Content-Type':'application/json'}

def classify(url):
    u=parse.urlsplit(str(url));host=u.hostname or ''
    if host in ('openrouter.ai','www.openrouter.ai'):
        if u.path.rstrip('/') in ('/api/v1/chat/completions','/v1/chat/completions'):return 'completion'
        raise RuntimeError('Unexpected OpenRouter endpoint blocked: '+u.path)
    if host in ('127.0.0.1','localhost','::1') or host in WIKI:return 'allow'
    raise RuntimeError('Unexpected external HTTP host blocked: '+host)

def install_guards():
    # Never use the user's actual remote API credential. Native Wikipedia/Wikidata
    # retrieval remains permitted, while generation is strictly loopback-only.
    os.environ['OPENROUTER_API_KEY']='local-only-no-remote-credentials'
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key,None)
    os.environ['NO_PROXY']='*';os.environ['no_proxy']='*'
    # Socket-level backstop for clients not explicitly adapted below.
    allowed_ips=set();getaddrinfo=socket.getaddrinfo
    def dns(host,*a,**k):
        h=host.decode() if isinstance(host,bytes) else str(host)
        try:local=ipaddress.ip_address(h).is_loopback
        except ValueError:local=h=='localhost'
        if not local and h not in WIKI:raise OSError('Nonlocal DNS denied: '+h)
        r=getaddrinfo(host,*a,**k)
        if h in WIKI:allowed_ips.update(x[4][0] for x in r)
        return r
    socket.getaddrinfo=dns
    old_results=(ROOT/'results').resolve();new_results=OUT.resolve()
    def guard(event,args):
        if event=='socket.connect':
            sock,addr=args
            if isinstance(addr,tuple):
                h=str(addr[0]);
                try:ok=ipaddress.ip_address(h).is_loopback
                except ValueError:ok=h=='localhost'
                if not ok and h not in allowed_ips:raise OSError('Nonlocal socket denied: '+h)
        # Prevent any accidental writes to prior benchmark results.
        if event=='open' and len(args)>=3 and isinstance(args[0],(str,bytes,os.PathLike)):
            flags=args[2] or 0
            if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                p=Path(os.fsdecode(args[0])).resolve()
                if p.is_relative_to(old_results) and not p.is_relative_to(new_results):raise PermissionError('Historical result write blocked: '+str(p))
        if event in ('os.rename','os.remove','os.rmdir','os.mkdir'):
            for v in args[:2] if event=='os.rename' else args[:1]:
                if isinstance(v,(str,bytes,os.PathLike)):
                    p=Path(os.fsdecode(v)).resolve()
                    if p.is_relative_to(old_results) and not p.is_relative_to(new_results) and p not in new_results.parents:raise PermissionError('Historical result mutation blocked: '+str(p))
    sys.addaudithook(guard)
    import requests
    old_send=requests.sessions.Session.send
    def send(self,req,**kwargs):
        if classify(req.url)=='completion':
            code,content,h=complete(req.body);r=requests.Response();r.status_code=code;r._content=content;r.headers.update(h);r.url=BASE+'/chat/completions';r.request=req;r.encoding='utf-8';return r
        return old_send(self,req,**kwargs)
    requests.sessions.Session.send=send
    # urllib transport support, including original imported urlopen aliases.
    class LocalResponse(io.BytesIO):
        def __init__(self,body,status,headers,url):super().__init__(body);self.status=self.code=status;self.headers=headers;self.url=url
        def getcode(self):return self.status
        def info(self):return self.headers
        def geturl(self):return self.url
    def opened(self,fullurl,data=None,timeout=socket._GLOBAL_DEFAULT_TIMEOUT):
        url=fullurl.full_url if isinstance(fullurl,request.Request) else fullurl
        if classify(url)=='completion':
            code,content,h=complete(data if data is not None else getattr(fullurl,'data',None));r=LocalResponse(content,code,h,BASE+'/chat/completions')
            if code>=400:raise error.HTTPError(r.url,code,'Local generation error',h,r)
            return r
        return original_open(self,fullurl,data,timeout)
    request.OpenerDirector.open=opened
    try:import httpx
    except ImportError:return
    old_httpx=httpx.Client.send
    def send_httpx(self,req,**kwargs):
        if classify(req.url)=='completion':
            code,content,h=complete(req.read());return httpx.Response(code,content=content,headers=h,request=req)
        return old_httpx(self,req,**kwargs)
    httpx.Client.send=send_httpx

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--methods',choices=['all','simple','arag'],default='all');p.add_argument('--datasets',default=DATASETS);p.add_argument('--sample',default='5');p.add_argument('--workers',type=int,default=12);p.add_argument('--batch',type=int,default=48);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from repository root')
    ds=a.datasets.split(',')
    if not ds or len(set(ds))!=len(ds) or any(x not in DATASETS.split(',') for x in ds) or a.workers<1 or a.batch<1 or (a.sample!='all' and (not a.sample.isdecimal() or int(a.sample)<1)):p.error('Invalid arguments')
    original=ORIGINAL.read_bytes()
    if sha(original)!=EXPECTED_ORIGINAL_SHA:raise RuntimeError('Original launcher SHA256 changed; do not run without reviewing it')
    s=transform(original.decode('utf-8'));model=model_check();print('LOCAL MODEL VERIFIED',model,flush=True)
    print('ORIGINAL LAUNCHER SHA256',sha(original),'\nLOCAL OUTPUT',OUT,'\nGeneration: temperature=0, max_tokens=4096, thinking disabled; no paid API. Historical retrieval unchanged.',flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    ident={'original_sha256':sha(original),'adapter_sha256':sha(Path(__file__).read_bytes()),'model':model,'output_cap':4096,'temperature':0.0,'thinking':False,'retrieval':'original historical runner, unchanged','historical_configuration_model':OLD,'actual_generation_model':MODEL,'endpoint':BASE}
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=OUT/'local_adapter_protocol.json'
        if marker.exists() and json.loads(marker.read_text())!=ident:raise RuntimeError('Protocol mismatch: choose a separate result root, do not mix checkpoints')
        if not marker.exists() and any(x.name not in ('.lock',) for x in OUT.iterdir()):raise RuntimeError('Unexpected existing results without adapter identity')
        atomic(marker,ident)
        install_guards();sys.dont_write_bytecode=True
        sys.argv=[str(ORIGINAL),'--methods',a.methods,'--datasets',a.datasets,'--sample',a.sample,'--workers',str(a.workers),'--batch',str(a.batch)]+(['--execute'] if a.execute else [])
        # Original __file__ preserves relative archive lookup. The file itself is not changed.
        module=types.ModuleType('__main__');module.__file__=str(ORIGINAL);module.__package__=None;module.__cached__=None
        sys.modules['__main__']=module
        module.__dict__['_local_run_adapter']=local_run
        exec(compile(s,str(ORIGINAL)+' [local adapter]','exec'),module.__dict__,module.__dict__)
if __name__=='__main__':main()
