import sys,json,re,time
from pathlib import Path
sys.path.insert(0,'/home/roccen/nemochonk-deploy/loadtest')
from dataset import post,MODEL
label=sys.argv[1];r=Path('/home/roccen/nemochonk-deploy/tune');rows=[]
tasks=[('17*19',323),('127+386',513),('12345-6789',5556),('144/12',12),('2**10',1024),('(37+19)*4',224),('999*7',6993),('10000/125',80),('sum of the integers from 1 through 100',5050),('number of seconds in 3 hours 17 minutes',11820),('greatest common divisor of 84 and 126',42),('least common multiple of 12 and 18',36)]
for expr,expected in tasks:
 start=time.monotonic();d=post('/v1/chat/completions',{'model':MODEL,'messages':[{'role':'user','content':'Compute '+expr+'. Return only the final integer, without explanation.'}],'max_tokens':512,'temperature':0,'reasoning_effort':'low'},timeout=180)
 text=d['choices'][0]['message'].get('content') or '';nums=re.findall(r'-?\d+',text.replace(',',''));ok=len(nums)==1 and int(nums[0])==expected
 rows.append({'task':expr,'expected':expected,'answer':text,'ok':ok,'seconds':time.monotonic()-start});print(json.dumps(rows[-1]),flush=True)
(r/(label+'-quality.json')).write_text(json.dumps(rows,indent=2));assert all(x['ok'] for x in rows),rows
