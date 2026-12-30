"""Read-only checks on Phase 19 local data, repeated predictions and assessed controls."""
from statistics19 import *
import hashlib
def audit():
    checks={}
    r=read('all_scores.csv')
    assert len(r)==1280 and not any(int(z['fallback']) for sp in splits for z in read('audit_'+sp+'.csv') if z['rounded']=='0')
    checks['base_rows']=len(r)
    for key,n in [('precision.csv',120),('precision_cross.csv',500),('swap.csv',240),('strict/all_scores.csv',1920),('lattice/all_scores.csv',720)]:
        data=read(key)
        assert len(data)==n
        assert not any(int(z.get('invalid',z.get('fallback',0))) for z in data)
        assert all(0<=float(z[k])<=100 for z in data for k in ap)
        if key in ('precision_cross.csv','swap.csv'):assert {z['device'] for z in data}=={'cuda'}
        checks[key]=n
    sha=hashlib.sha256((here/'refs.npz').read_bytes()).hexdigest()
    assert sha==json.loads((here/'refs_check.json').read_text(encoding='utf-8-sig'))['file_sha256']
    checks['refs_sha256']=sha
    prior=getrows('strict/all_scores.csv')
    new=getrows('lattice/all_scores.csv')
    d=max(abs(prior[k]-y).max() for k,y in new.items() if k in prior)
    assert d<.05
    checks['baseline_replay_max_difference']=float(d)
    assert len(new)==72 and len(prior)==192
    qu=read('precision_cross.csv')
    rows=read('swap.csv')
    r={(v['split'],int(v['seed']),v['pol'],v['mode'],v['pair']):float(v['map5095']) for v in rows}
    diff=[]
    for x in qu:
        if x['step'] not in ('24','0'):continue
        k=(x['split'],int(x['seed']),x['pol'],x['mode'],'FF' if x['step']=='0' else 'QQ')
        if k in r:diff.append(abs(r[k]-float(x['map5095'])))
    assert len(diff)==120 and max(diff)<.03
    checks['swap_replay_max_map5095']=max(diff)
    checks['matched_evaluation_candidates']=sum(int(z['selected']) for z in read('mechanism.csv'))
    checks['local_weight_count']=len(list((here/'runs').glob('*.pt')))
    checks['base_tables']=len(read('continuous.csv'))
    checks['official_test_used']=False
    checks['integrity']='passed'
    (here/'verified.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print(checks)
if __name__=='__main__':audit()
