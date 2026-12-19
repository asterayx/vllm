from pathlib import Path
import sys,os,subprocess as sp,time,json,re,urllib.request
d=Path(__file__).resolve().parent;os.chdir(d)
tag=sys.argv[1]
s=(d/'bench.py').read_text().split("if mode!='extra':")[0]
sys.argv.append('extra')
exec(s)
m=metrics()
assert not m['num_requests_running'] and not m['num_requests_waiting']
test('128x8',131072,8)
