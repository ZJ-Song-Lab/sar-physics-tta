"""Cooperative GPU backfill for later seeds, within a fixed memory budget."""
import subprocess,os,time
import counterfactual as cf
from common import *
def free_gpu():
    line=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits','-i','0'],text=True,timeout=6).strip()
    return tuple(map(int,line.split(',')))
def check_headroom(dev):
    if dev!='cuda':return
    free,usage=free_gpu()
    if free<3000:raise InterruptedError('yield device to other users')
def in_main(seed):
    text=(HERE/'counterfactual.log').read_text(errors='ignore')
    return any(f'start {m} {seed} ' in text for m in cf.ARMS)
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.215)
    cf.check=check_headroom
    for seed in reversed(SEEDS):
        if in_main(seed):break
        need=[m for m in cf.ARMS if not fname(m,seed).exists()]
        if not need:continue
        sample=train_data(seed)
        for m in need:
            if in_main(seed):sys.exit()
            if fname(m,seed).exists():continue
            torch.cuda.empty_cache()
            for j in range(100):
                free,util=free_gpu()
                if free>5050 and util<90:break
                time.sleep(4)
            else:sys.exit()
            if in_main(seed):sys.exit()
            print('headroom',free,util,flush=True)
            try:cf.factorial(seed,sample,m,'cuda')
            except (InterruptedError,torch.cuda.OutOfMemoryError) as exc:
                print('return to main worker',exc,flush=True)
                sys.exit()
        del sample

