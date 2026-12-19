import os,json
from pathlib import Path
p=Path(__file__).resolve().parent
cmd=json.loads((p/'launch.json').read_text())
env=os.environ.copy()
env.update(VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL='0',CUDA_HOME='/usr/local/cuda-13.2',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HOME='/home/roccen/.cache/huggingface',HF_HUB_OFFLINE='1',PYTHONPATH=str(p/'vllm'),PATH=str(p/'.venv/bin')+':/usr/local/cuda-13.2/bin:'+env.get('PATH','/usr/bin:/bin'))
f=p/'tune/runtime-env.json'
if f.exists():env.update(json.loads(f.read_text()))
env['PYTHONPATH']=env.get('PYTHONPATH','')+':'+str(p/'tune')
os.chdir(p/'vllm')
os.execve(cmd[0],cmd,env)
