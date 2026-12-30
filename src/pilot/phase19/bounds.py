"""Numerical audit only. Never change a model score or a valid interior coordinate."""
from pathlib import Path
import numpy as np,csv
here=Path(__file__).resolve().parent
updates=[]
for path in (here/'preds').glob('*.npz'):
    with np.load(path) as z: out=dict(z)
    changed=False
    for key,q in out.items():
        assert np.all(q[:,2:]>q[:,:2]) and np.isfinite(q).all()
        bad=((q>64)|(q<0)).any(1)
        if not bad.any():continue
        assert key in ('regret','rotated') and q.min()>=0 and q.max()<=64+2*np.spacing(np.float32(64))
        updates.append((path.name,key,int(bad.sum()),float(q.max()-64)))
        out[key]=np.clip(q,0,64)
        changed=True
    if changed:
        temp=path.with_suffix('.tmp')
        with temp.open('wb') as fp:np.savez(fp,**out)
        temp.replace(path)
if updates:
    with (here/'bound_audit.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['file','mode','clipped','excess'])
        w.writerows(updates)
print('roundoff entries',sum(x[2] for x in updates))
