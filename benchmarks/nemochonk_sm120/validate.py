import json,time,urllib.request
from pathlib import Path
root=Path('/home/roccen/nemochonk-deploy');results=[]
def request(port,path,body=None):
 data=None if body is None else json.dumps(body).encode()
 req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers={'Content-Type':'application/json'})
 start=time.monotonic()
 with urllib.request.urlopen(req,timeout=300) as r:
  raw=r.read();status=r.status
 return {'status':status,'elapsed_seconds':round(time.monotonic()-start,3),'body':json.loads(raw)}
def record(name,r):
 results.append({'name':name,**r});(root/'validation.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));print(name,json.dumps(r,ensure_ascii=False),flush=True)
models=request(8000,'/v1/models');record('models',models)
assert any(m['id']=='nemochonk-flash-422b-a24b-preview' for m in models['body']['data'])
base={'model':'nemochonk-flash-422b-a24b-preview','temperature':1.0,'top_p':1.0,'min_p':.005,'max_tokens':512,'reasoning_effort':'low'}
r=request(8000,'/v1/chat/completions',{**base,'messages':[{'role':'user','content':'请只回答数字：2+3等于几？'}]});record('chat',r)
assert '5' in (r['body']['choices'][0]['message'].get('content') or '')
r=request(8000,'/v1/chat/completions',{**base,'model':'inkling-2-small','messages':[{'role':'user','content':'Reply with exactly: READY'}]});record('legacy_alias',r)
assert 'READY' in (r['body']['choices'][0]['message'].get('content') or '')
r=request(8000,'/v1/chat/completions',{**base,'messages':[{'role':'system','content':'You must use the provided get_weather tool to answer weather questions.'},{'role':'user','content':'What is the current weather in Paris? Call get_weather.'}],'tools':[{'type':'function','function':{'name':'get_weather','description':'Get current weather for a city.','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}],'tool_choice':'auto'});record('tool_call',r)
calls=r['body']['choices'][0]['message'].get('tool_calls');assert calls and calls[0]['function']['name']=='get_weather'
json.loads(calls[0]['function']['arguments'])
body={**base,'messages':[{'role':'user','content':'Reply with exactly: STREAM_OK'}],'stream':True}
req=urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
content='';done=False;start=time.monotonic()
with urllib.request.urlopen(req,timeout=300) as r:
 for line in r:
  line=line.decode().strip()
  if line=='data: [DONE]':done=True;break
  if line.startswith('data: '):
   d=json.loads(line[6:]);content+=''.join(x.get('delta',{}).get('content') or '' for x in d.get('choices',[]))
record('stream',{'content':content,'done':done,'elapsed_seconds':round(time.monotonic()-start,3)})
assert done and 'STREAM_OK' in content
record('gateway_health',request(8000,'/health'))
print('VALIDATION_OK',flush=True)
