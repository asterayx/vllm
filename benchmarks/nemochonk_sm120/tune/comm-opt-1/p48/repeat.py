from pathlib import Path
import sys,os,subprocess as sp
a=Path(__file__).resolve().parent
d=a.parent
sys.path.insert(0,str(d));os.chdir(d)
tag=sys.argv[1]
src=(d/'bench.py').read_text().split("if mode!='extra':")[0]
sys.argv.append('extra')
__file__=str(d/"bench.py")
exec(compile(src,str(d/'bench.py'),'exec'))
m=metrics()
assert not m['num_requests_running'] and not m['num_requests_waiting']
for size,count,key in [(32768,1,'single32'),(131072,1,'single128'),(32768,8,'32x8')]:
 test('repeat_'+key,size,count)
sp.run([sys.executable,'analyze.py',tag],check=True)
