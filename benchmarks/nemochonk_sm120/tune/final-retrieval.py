import sys
sys.path.insert(0,'/home/roccen/nemochonk-deploy/loadtest')
import json,time,urllib.request,traceback
from pathlib import Path
from dataset import make_prompt,URL,MODEL
p=Path('/home/roccen/nemochonk-deploy/tune/final-load');results=[]
for size in [8192,32768,131072]:
 msgs,codes,count=make_prompt(size)
 text=msgs[0]['content'];text=text[:text.index('</log>')+6]+'\nReturn only a JSON object containing the exact values of start_code, middle_code, end_code found in the AUDIT CHECKPOINT records. Do not summarize the log.'
 body={'model':MODEL,'messages':[{'role':'user','content':text}],'max_tokens':1536,'temperature':0,'reasoning_effort':'low','stream':True,'stream_options':{'include_usage':True}}
 req=urllib.request.Request(URL+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 first=None;answer_first=None;start=time.perf_counter();content='';reasoning='';usage=None;done=False;fin=None
 print('RETRIEVAL_START',size,flush=True)
 try:
  with urllib.request.urlopen(req,timeout=1200) as r:
   for line in r:
    line=line.decode().strip()
    if line=='data: [DONE]':done=True;break
    if not line.startswith('data: '):continue
    d=json.loads(line[6:])
    if 'error' in d:raise RuntimeError(d['error'])
    if d.get('usage'):usage=d['usage']
    for c in d.get('choices',[]):
     delta=c.get('delta',{});a=delta.get('content') or '';b=delta.get('reasoning') or delta.get('reasoning_content') or ''
     if (a or b) and first is None:first=time.perf_counter()
     if a and answer_first is None:answer_first=time.perf_counter()
     content+=a;reasoning+=b
     if c.get('finish_reason'):fin=c['finish_reason']
  elapsed=time.perf_counter()-start
  row={'target_context':size,'usage':usage,'first_token_s':first-start if first else None,'first_answer_s':answer_first-start if answer_first else None,'latency_s':elapsed,'finish_reason':fin,'done':done,'correct_codes':sum(v in content for v in codes.values()),'expected_codes':codes,'content':content,'reasoning':reasoning}
 except Exception:row={'target_context':size,'error':traceback.format_exc()}
 results.append(row);(p/'retrieval-results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in row.items() if k not in ['reasoning','expected_codes']},ensure_ascii=False),flush=True)
print('RETRIEVAL_COMPLETE',flush=True)
