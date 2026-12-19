from pathlib import Path
import sqlite3,statistics as st,json,collections as c
s=sqlite3.connect("file:nsys/full.sqlite?mode=ro",uri=True)
k='CUPTI_ACTIVITY_KIND_KERNEL'
def q(p):return s.execute(p.replace("@",k)).fetchall()
def series(a):
 return dict(n=len(a),median=round(st.median(a)/1e6,5),mean=round(st.mean(a)/1e6,5),min=round(min(a)/1e6,5),max=round(max(a)/1e6,5))
def span(t):
 z=[]
 for a,b in sorted(t):
  if z and z[-1][1]>=a:z[-1]=(z[-1][0],max(z[-1][1],b))
  else:z.append((a,b))
 return sum(b-a for a,b in z)
result=dict(devices=q('select deviceId,count(*) from @ group by 1'),timing={},kernels={},unit='ms')
allp=c.defaultdict(list)
for rank in range(4):
 graphs=[]
 for dev in [rank,rank+4]:
  rows=q(f'select min(start),max(end),graphId,count(*) from @ where deviceId={dev} and graphId is not null group by correlationId,graphId order by 1')
  graphs.append([(a,b)for a,b,g,n in rows if n>900])
 first,last=graphs
 assert len(first)==len(last)==30
 for i,((a,b),(u,v)) in enumerate(zip(first[:-1],last[:-1])):
  t=first[i+1][0]
  assert a<b<=u<v<t
  dr=q(f'select min(start),max(end),count(*) from @ where deviceId={rank+4} and graphId in(47,68) and start>{v} and end<{t} group by graphId,correlationId order by 1')
  assert len(dr)==3
  ar=q(f"select start,end,v.value from @ join StringIds v on shortName=v.id where deviceId in ({rank},{rank+4}) and graphId=23 and start>={a} and end<={v}")
  def nccl(f):return 'nccl' in f.lower()
  plain=span([(x,y)for x,y,f in ar if not nccl(f)])
  aronly=span([(x,y)for x,y,f in ar])-plain
  for name,x in dict(cycle=t-a,stage0=b-a,handoff=u-b,stage1=v-u,head_sample=dr[0][0]-v,draft_span=dr[-1][1]-dr[0][0],next_first=t-dr[-1][1],nonoverlap_collective=aronly).items():allp[name].append(x)
result['timing']={k:series(x) for k,x in allp.items()}
for a,condition in [('target','graphId=23'),('draft','graphId in(47,68)')]:
 rows=q(f'select v.value,gridX,gridY,gridZ,count(*),sum(end-start) from @ join StringIds v on shortName=v.id where deviceId in(0,4) and {condition} group by 1,2,3,4 order by 6 desc')
 result['kernels'][a]=[[n,g,h,z,round(count/30,2),round(ns/3e7,4)]for n,g,h,z,count,ns in rows]
print(result['timing'])
Path('profile.json').write_text(json.dumps(result,indent=2))
