from pathlib import Path
import re,sys,json,statistics as st,math
a=Path(__file__).resolve().parent;d=a.parent;b=d.parents[1]
def get(label,suffix):
 p=b/('perf/com_'+label+'-'+suffix+'.prom')
 return {k:float(v) for k,v in re.findall(r'^vllm:(spec_decode_num_\w+_total|generation_tokens_total|request_decode_time_seconds_sum)\{[^}]*\} ([.0-9eE+-]+)',p.read_text(),re.M)}
def summarize(label):
 x=json.loads((d/label/'report.json').read_text());u=get(label,'after');v=get(label,'before')
 diff={k:y-v.get(k,0)for k,y in u.items()}
 steps=diff['spec_decode_num_drafts_total']
 tps=x['short_tps']
 sh={key:round(st.mean(tps[i::3]),3)for i,key in enumerate(['code','chinese','seq'])}
 info=dict(median=round(x['short']['dec'],3),**sh,ms=round(diff['request_decode_time_seconds_sum']*1000/steps,3),accept=round(1+diff['spec_decode_num_accepted_tokens_total']/steps,3),k=round(diff['spec_decode_num_draft_tokens_total']/steps,2))
 print(label,info)
 for k in ['8k','single32','single128','32x8','128x8']:
  if k not in x:continue
  row=x[k];m=row.get('metrics')
  r=dict(tt=round(row['tt'],4),dec=round(row['dec'],3),out=round(row['out'],3))
  if k=='8k':r.update(n=row['n'],p95=row['p95'])
  if m and k.startswith('single'):
   steps=m['spec_decode_num_draft_tokens_total']/info['k']
   r.update(ms=round((row['wall']-row['tt'])*1000/steps,3),accept=round(1+m['spec_decode_num_accepted_tokens_total']/steps,3))
  info[k]=r
 print('  ', info.get('single32'),info.get('8k'))
 return info
out={}
for label in sys.argv[1:]:
 if (d/label/'report.json').exists():out[label]=summarize(label)
(a/'compare.json').write_text(json.dumps(out,indent=2))
