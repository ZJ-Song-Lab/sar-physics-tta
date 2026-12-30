"""Rerun any CPU fallback groups on CUDA for a single-device phase-19 sweep."""
from precision_cross import *
from archived import _full
def rerun():
    path=HERE/'precision_cross.csv'
    rec=list(csv.DictReader(path.open()))
    assert len(rec)==500
    todo={(int(z['seed']),int(z['step']),z['split'],z['pol']) for z in rec if z['device']=='cpu'}
    if not todo:return
    fp,gt=original()
    check=[]
    for seed,step,sp,pol in todo:
        assert choice()=='cuda'
        src=fp if not step else (fp*(step/24)).round().mul_(24/step).clamp_(0,255)
        full=_full(seed,sp,pol)
        keep=full[:,:,4]>=.05
        d=torch.from_numpy(full[keep]);ix=torch.from_numpy(np.where(keep)[0]).long()
        p=render(src,ix,d)
        out=evaluate(p,d,dict(models(seed)),seed,'cuda')
        for z in rec:
            if (int(z['seed']),int(z['step']),z['split'],z['pol'])!=(seed,step,sp,pol):continue
            boxes,bad=scores.replace_boxes(full,keep,out[z['mode']],False)
            m=scores.score([b[b[:,4]>0] for b in boxes],gt)
            check.append(dict(z,**{'cuda_'+k:v for k,v in m.items()}))
            z.update(device='cuda',invalid=bad,**m)
    export(HERE/'device_recheck.csv',list(check[0]),check)
    export(path,list(rec[0]),rec)
    print('replayed on cuda',len(check))
if __name__=='__main__':rerun()
