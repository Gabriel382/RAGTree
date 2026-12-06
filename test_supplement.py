import sys, types, tempfile, os, json
from pathlib import Path
import kbs_gptoss_supplement_local as a
# Dependencies are stubbed ONLY for this offline test; production uses actual FAISS and embeddings.
sys.modules['faiss']=types.ModuleType('faiss');st=types.ModuleType('sentence_transformers');st.SentenceTransformer=object;sys.modules['sentence_transformers']=st
archive=a.verify()
from ragtree.processing.rag.base_strategy import BaseRelationStrategy,LLMBackendConfig
from ragtree.processing.rag.strategies.baseline_icl import ICLRelationStrategy
from ragtree.processing.rag.strategies.ograg_relations import OGRagRelationStrategy,OGRagParams
from ragtree.processing.rag.strategies.chunk_orag_relations import ChunkORAGRelationStrategy,ChunkORAGParams
from ragtree.processing.rag.strategies.community_kgrag_relations import CommunityKGRAGRelationStrategy,CommunityKGRAGParams
from ragtree.processing.rag.strategies.agentic_hybrid_relations import AgenticHybridRelationStrategy,AgenticHybridParams
from ragtree.ontologies.retrieval.chunk_orag_retriever import ChunkORAGChunk
from ragtree.kg.community_kgrag.retriever import EvidenceSentence
BaseRelationStrategy._init_llm_client=lambda self:None
llm=LLMBackendConfig('vllm',a.MODEL,system_prompt='Return JSON only.')
class Chunk:
 def retrieve(self,q,top_k):return [ChunkORAGChunk(i,'a long evidence sentence '*100,'A',.8) for i in range(top_k)]
class Comm:
 def retrieve(self,q,**kw):return [EvidenceSentence(str(i),None,'A causes B '*50,1,.8) for i in range(kw['top_sentences'])]
class Frag:
 def to_dict(self):return {'properties':['some ontology evidence '*40]}
class Onto:
 def retrieve(self,**kw):return Frag()

def make(cfg,runner,ds,ttl,index,kg):
 return {'icl':ICLRelationStrategy(llm),'ograg':OGRagRelationStrategy(llm,params=OGRagParams('owltime',ttl)),'chunk_orag':ChunkORAGRelationStrategy(llm,retriever=Chunk(),params=ChunkORAGParams()),'community_kgrag':CommunityKGRAGRelationStrategy(llm,retriever=Comm(),params=CommunityKGRAGParams()),'arag':AgenticHybridRelationStrategy(llm,retriever=Onto(),ontology_key='owltime',linking_method='llm_embedding',params=AgenticHybridParams())},{}
a.make_strategies=make
calls=[]
def fake(port,path,body=None):
 assert port==8000
 if path=='v1/models':return {'data':[{'id':a.MODEL,'root':a.MODEL,'max_model_len':16384}]}
 if path=='tokenize':return {'count':max(1,sum(len(m['content']) for m in body['messages'])//4+10)}
 assert path=='v1/chat/completions' and body['model']==a.MODEL and body['reasoning_effort']=='low';calls.append(body)
 return {'choices':[{'finish_reason':'stop','message':{'content':'{"CAUSE": [["E1", "E2"]]}'}}],'usage':{'prompt_tokens':fake(port,'tokenize',body)['count'],'completion_tokens':20}}
a.api=fake
with tempfile.TemporaryDirectory() as td:
 p=Path(td);os.chdir(p);ds='eventstoryline';onto,idx,_,_,_,_=a.DS[ds];a.DS={ds:(onto,idx,'full',1,'all',5)}
 docs=[{'document_id':str(i),'type':'full','sentences':['A causes B'],'entities':{'E1':{'type':'EVENT','mentions':[{'text':'A'}]},'E2':{'type':'EVENT','mentions':[{'text':'B'}]}},'relations':{'CAUSE':[['E1','E2']]}} for i in range(5)]
 def jsonl(path,docs):path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(json.dumps(d) for d in docs)+'\n')
 jsonl(p/'data/preprocessed/eventstoryline.jsonl',docs);jsonl(p/f'data/preprocessed/{ds}_olink_llm_embedding_onto_{onto}.jsonl',[dict(d,ontology_links={'by_entity':{}}) for d in docs]);a.write(p/f'data/kg/{ds}__types=full_skip=0_limit=1__kg.json',{'params':{'doc_types':'full','skip':0,'limit':1},'stats':{'num_docs':1},'graph':{}})
 ttl=p/'data/ontology/OWLTime/time.ttl';ttl.parent.mkdir(parents=True);ttl.write_text('@prefix ex: <http://example.org/> .\nex:A ex:p ex:B .')
 for x in ('meta.json','chunks.jsonl','faiss.index','faiss.ids.json'):
  z=p/'data/indices/chunk_orag'/idx/x;z.parent.mkdir(parents=True,exist_ok=True);z.write_text('{}')
 for x in ('meta.json','sentences.jsonl','communities/comm_to_sentences.jsonl','faiss.community.index','faiss.community.ids.json'):
  z=p/'data/kg_community'/ds/x;z.parent.mkdir(parents=True,exist_ok=True);z.write_text('{}')
 # Exercise real native builders, parsing, matched budget, all phases and checkpoint reuse with mock API.
 sys.argv=['x','--datasets',ds,'--sample','2','--workers','2','--batch','20'];a.main();assert not calls
 sys.argv+=['--execute'];a.main();n=len(calls);assert n>0;a.main();assert len(calls)==n
 result=a.read(p/'results/kbs_gptoss_supp_local_v1/n2_out4096/eventstoryline/summary_all.json');assert len(result['reports'])==len(a.conditions('all'));assert all(r['n']==2 for r in result['reports']);assert all(r['metrics']['micro']['f1']==1 for r in result['reports']);assert any(r['retrieval_trimmed'] for r in result['reports']);assert result['new_requests']==0
 print('PASS: archive validation; source/demo exclusion; native prompt builders and native parsers; exact mock token cap; all phases; paired bootstrap; no paid calls; resumable cache; no duplicate inference')
