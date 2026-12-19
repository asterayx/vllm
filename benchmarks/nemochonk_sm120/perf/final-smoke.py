import json,urllib.request,time
from pathlib import Path
root=Path('/home/roccen/nemochonk-deploy');rows=[]
def post(name,path,body):
 req=urllib.request.Request('http://127.0.0.1:8000'+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json','anthropic-version':'2023-06-01'})
 start=time.monotonic()
 with urllib.request.urlopen(req,timeout=180) as r:result=json.load(r)
 rows.append({'name':name,'seconds':time.monotonic()-start,'body':result})
 print(name,json.dumps(result,ensure_ascii=False),flush=True)
 return result
prior=json.loads((root/'validation.json').read_text());call=next(r for r in prior if r['name']=='tool_call')['body']['choices'][0]['message']['tool_calls'][0]
msgs=[{'role':'user','content':'What is the weather in Paris?'},{'role':'assistant','content':None,'tool_calls':[call]},{'role':'tool','tool_call_id':call['id'],'content':'{"city":"Paris","temperature_celsius":22,"conditions":"sunny"}'}]
r=post('tool_roundtrip','/v1/chat/completions',{'model':'nemochonk-flash-422b-a24b-preview','max_tokens':256,'reasoning_effort':'low','temperature':1,'top_p':1,'min_p':.005,'messages':msgs,'tools':[{'type':'function','function':{'name':'get_weather','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}]})
assert '22' in (r['choices'][0]['message'].get('content') or '')
r=post('anthropic_messages','/v1/messages',{'model':'inkling-2-small','max_tokens':256,'messages':[{'role':'user','content':'Reply with exactly: ANTHROPIC_OK'}]})
assert any('ANTHROPIC_OK' in b.get('text','') for b in r['content'])
r=post('responses','/v1/responses',{'model':'inkling-2-small','max_output_tokens':256,'input':'Reply with exactly: RESPONSES_OK'})
assert any('RESPONSES_OK' in c.get('text','') for b in r['output'] for c in b.get('content',[]))
from concurrent.futures import ThreadPoolExecutor
import re
cases=[('concurrent_math','Compute 17*19. Reply only with the number.','323'),('concurrent_marker','Reply with exactly: CONCURRENT_OK','CONCURRENT_OK'),('concurrent_sequence','Write the integers 1 through 10 separated by commas. No explanation.',None)]
def concurrent_case(case):
 name,prompt,expected=case
 r=post(name,'/v1/chat/completions',{'model':'nemochonk-flash-422b-a24b-preview','max_tokens':256,'reasoning_effort':'low','temperature':0,'messages':[{'role':'user','content':prompt}]})
 text=r['choices'][0]['message'].get('content') or ''
 if expected is not None:assert expected in text,(name,text)
 else:assert list(map(int,re.findall(r'\d+',text)))==list(range(1,11)),text
with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(concurrent_case,cases))
(root/'perf/compatibility-final.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));print('FINAL_COMPATIBILITY_OK',flush=True)
