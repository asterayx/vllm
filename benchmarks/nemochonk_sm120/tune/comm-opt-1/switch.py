"""Apply one tested profile after draining. Keep benchmark records intact."""
from pathlib import Path
import sys,time,json,subprocess,os
d=Path(__file__).resolve().parent;os.chdir(d)
key=sys.argv[1]
if key not in ('long','p3','fast','original'):
 raise SystemExit('Usage: switch.py long|p3|fast|original')
if key=='original':
 label=key
else:
 label='switch-'+key+'-'+str(time.time_ns())
 profile={'long':'rapid', 'p3':'long','fast':'fast'}[key]
 cfg=json.loads((d/(profile+'.json')).read_text())
 if key=='long':
  lib=Path(cfg['env']['NEMO_DECODE_GEMV'])
  module=d.parents[1]/'vllm/vllm/models/mistral/mistral_large5/nvidia/small_projection.py'
  if not lib.is_file() or not module.is_file():
   raise SystemExit('Missing optimized kernel or module. Use p3 for the earlier profile.')
 if key=='fast':assert Path(cfg['env']['NCCL_TUNER_PLUGIN']).is_file()
 (d/(label+'.json')).write_text(json.dumps(cfg,indent=2))
subprocess.run([sys.executable,'apply.py',label,'none'],check=True)
print('Profile',key,'is ready.')
