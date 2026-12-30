"""Import only verified stable checkpoints copied by stable19.py, preserve local control replicas."""
from pathlib import Path
import sys,hashlib,shutil,json,time,os
from evaluate import *
bk=HERE.parents[2]/'SAR_server_backup'
remote=bk/'4-dinghuibianyua'
def transfer(tag,name,seed):
    fn='phase19/runs/'+fname(name,seed).name
    mp=bk/(tag+'_manifest.json')
    if not mp.exists():return False
    try:l,h,_=json.loads(mp.read_text())['files'][fn]
    except (json.JSONDecodeError,KeyError):return False
    dest=fname(name,seed)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==h:return True
    src=remote/fn
    if not src.exists() or hashlib.sha256(src.read_bytes()).hexdigest()!=h:return False
    tmp=dest.with_suffix('.import')
    shutil.copyfile(src,tmp)
    assert hashlib.sha256(tmp.read_bytes()).hexdigest()==h
    tmp.replace(dest)
    return True
if __name__=='__main__':
    what,tag=sys.argv[1:3]
    names=ARMS if what=='factor' else ('common','independent','regret')
    pending=list(SEEDS)
    while pending:
        for seed in pending.copy():
            if all(transfer(tag,n,seed) for n in names):
                print('verified',seed,flush=True)
                main(what,[seed]);pending.remove(seed)
        if pending:
            if '--wait' not in sys.argv:break
            time.sleep(8)
    if pending:print('pending',pending)

