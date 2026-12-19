from pathlib import Path
import json
d=Path(__file__).resolve().parent
x={}
for grp in ('0123','4567'):
 results={p.stem:json.loads(p.read_text())['med'] for p in sorted((d/('micro'+grp)).glob('*.json'))}
 assert len(results)==10
 x[grp]=results
print('microseconds per AllReduce (4x5632, 4x1536, 2048x5632)')
for k in x['0123']:
 print(k,*[[x[grp][k][t] for t in ['4','4004','2048']]for grp in x])
(d/'micro_results.json').write_text(json.dumps(x,indent=2))
