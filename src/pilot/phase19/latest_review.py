import csv, numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return list(csv.DictReader((HERE/p).open()))
base=read('tta/all_scores.csv')
arms={'physics_residual':read('phys/residual_scores.csv'),'edge_residual':read('edge/scores.csv')}
seeds=('3407','42','123','2026','827');splits=('new','blind','external','rescaled')
out=[]
for arm,rows in arms.items():
 for sp in splits:
  d=[]
  for s in seeds:
   a=np.mean([float(r['map5095']) for r in base if r['split']==sp and r['seed']==s and r['mode']=='baseline'])
   b=np.mean([float(r['map5095']) for r in rows if r['split']==sp and r['seed']==s])
   d.append(b-a)
  out.append(dict(method=arm,split=sp,mean_delta=float(np.mean(d)),median_delta=float(np.median(d)),wins=int(sum(x>0 for x in d)),seeds=len(d),deltas=' '.join(f'{x:.4f}' for x in d)))
with (HERE/'latest_review.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for r in out:print(r)
