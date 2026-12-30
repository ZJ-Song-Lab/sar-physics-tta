"""Paired review after the full 25-configuration training queue reaches its end."""
from statistics19 import *
def review():
    dst='coupling/'
    raw=read(dst+'all_scores.csv')
    assert len(raw)==720 and not any(int(z['invalid']) for z in raw)
    data=getrows(dst+'all_scores.csv')
    assert len(data)==72
    pairs=[]
    gate=True
    for sp in splits:
        for suff in ('','_ratio','_raw'):
            a='interaction'+suff
            for k in ('joint','main_effects','unpaired','clean5','nobin'):
                b=k+suff
                rows=paired(data[sp,a],data[sp,b],a,b,sp)
                pairs.extend(rows)
                if not suff:
                    for z in rows[1:]:
                        if sp in splits[:2]:
                            gate &= bool(z['delta']>=(2 if z['metric']=='ap75' else 1) and z['wins']>=3)
                        else:gate &= bool(z['delta']>=0)
    save(dst+'paired.csv',pairs)
    detail={'rows':len(raw),'wins_screen':bool(gate),'status':'independent validation required' if gate else 'do not promote this loss','official_test_used':False}
    (here/dst/'screen.json').write_text(json.dumps(detail,indent=2))
    print(detail,flush=True)
if __name__=='__main__':review()
