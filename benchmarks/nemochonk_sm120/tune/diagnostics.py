import os,json,signal,time
from pathlib import Path
class MemoryDiagnostics:
    def init_worker_extension(self):
        path=Path(os.environ['TUNE_DIAG_DIR']);path.mkdir(parents=True,exist_ok=True)
        (path/f'rank{self.rank}.pid').write_text(str(os.getpid()))
        signal.signal(signal.SIGUSR1,lambda *_:self.tune_save_stats())
    def tune_save_stats(self):
        import torch
        s=torch.cuda.memory_stats()
        keys=['allocated_bytes.all.current','reserved_bytes.all.current','active_bytes.all.current','inactive_split_bytes.all.current','allocated_bytes.all.peak','reserved_bytes.all.peak','num_alloc_retries','num_ooms']
        data={k:s.get(k,0) for k in keys};data.update(rank=self.rank,pid=os.getpid(),time=time.time())
        p=Path(os.environ['TUNE_DIAG_DIR'])/f'rank{self.rank}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data));tmp.replace(p)
