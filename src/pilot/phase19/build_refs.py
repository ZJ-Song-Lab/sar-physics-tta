"""Full-chip amplitude references for Phase 19. Uses CPU only; no fitting or label extraction."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
PROJ = PILOT.parents[1]
EXTERNAL = PILOT / 'phase15' / 'external_cache'
FOLDERS = dict(cal='', holdout='', fresh='holdout_unseen', new='phase3_unseen', blind='phase4_val')
SIZES = dict(cal=117, holdout=0, fresh=0, new=297, blind=600, external=380)
LUT = np.expm1(np.arange(256, dtype=np.float64) / 24.0)
LUT32 = LUT.astype(np.float32)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def digest(x):
    return hashlib.sha256(x).hexdigest()

def quantize(x):
    assert np.isfinite(x).all()
    return np.rint(24*np.log1p(x.clip(0))).clip(0, 255).astype('u1')

def medians(chip):
    # chip is [C,Y,X]. Quantile in amplitude, including the midpoint of an even pair.
    side = chip.shape[-1]//8
    assert chip.shape == (2,side*8,side*8) and chip.dtype == np.uint8
    blocks = chip.reshape(2,8,side,8,side).transpose(1,3,0,2,4).reshape(8,8,2,-1)
    mid = side*side//2
    halves = np.partition(blocks,(mid-1,mid),axis=-1)[...,mid-1:mid+1]
    return LUT[halves].mean(axis=-1).astype(np.float32)

def check_median(chip, result):
    side = chip.shape[-1]//8
    amp = LUT[chip].reshape(2,8,side,8,side)
    direct = np.median(amp, axis=(2,4)).transpose(1,2,0).astype(np.float32)
    np.testing.assert_array_equal(direct,result)

def ossdd(sp, root):
    rows = read(PILOT/'phase4/runs'/f'{sp}.json')
    keys = [r['key'] for r in rows]
    assert keys == [r['key'] for r in read(PROJ/'profiles8'/f'{sp}.json')]
    assert keys == [r['key'] for r in read(PILOT/'phase5/crops'/f'{sp}.json')]
    assert len(keys)==len(set(keys))
    groups={}
    for i,r in enumerate(rows):
        src = r['source']
        assert src.startswith(('train-', 'val-')) and Path(src).name == src
        groups.setdefault(src, []).append((i,r['key']))
    refs = np.full((len(keys),8,8,2),np.nan, dtype='f4')
    with np.load(PROJ/'native9'/f'{sp}.npz') as prev:
        mask = np.unpackbits(prev['mask'],axis=2).astype(bool)
        amp = prev['amp']
    offsets = np.r_[0,mask.sum((1,2)).cumsum()]
    assert mask.shape == (len(keys),512,512) and amp.shape == (offsets[-1],2)
    hashes = [None]*len(keys)
    for src,items in groups.items():
        with tarfile.open(root/'OSSDD_partial'/FOLDERS[sp]/(src+'.tar'),'r:') as tf:
            for i,key in items:
                channels = []
                for pol in ('vv','vh'):
                    with tf.extractfile(f'{key}.{pol}.tif') as stream:
                        z = tifffile.imread(io.BytesIO(stream.read()), maxworkers=1)
                    assert z.ndim==2 and z.shape[0] == z.shape[1] and z.shape[0]>=512
                    start=(len(z)-512)//2
                    channels.append(quantize(z[start:start+512,start:start+512]))
                chip = np.stack(channels)
                assert np.array_equal(chip[:,mask[i]].T,amp[offsets[i]:offsets[i+1]]),key
                refs[i] = medians(chip)
                hashes[i] = digest(chip.tobytes())
                if i % 100 == 0:
                    check_median(chip,refs[i])
    return refs, keys, hashes, dict(sparse_pixels_checked=int(offsets[-1]),chips_with_sparse_pixels=int((np.diff(offsets)>0).sum()),sources=sorted(groups))

def dssdd(root):
    record = read(EXTERNAL/'manifest.json')
    label_file = EXTERNAL/'external.json'
    assert digest(label_file.read_bytes())==record['labels_sha256']
    keys = [r['key'] for r in read(label_file)]
    with np.load(EXTERNAL/'compact.npz') as z:
        img = z['img']
    assert img.shape==(380,2,256,256) and img.dtype==np.uint8
    files=sorted((root/'DSSDD'/'originalTIF'/'test').glob('*.tif'))
    assert keys == ['DSSDD_'+p.stem for p in files]
    assert len(keys)==len(set(keys))==len(img)
    refs = np.empty((len(keys),8,8,2),np.float32)
    hashes = []
    for i,path in enumerate(files):
        a=tifffile.imread(path,maxworkers=1)
        direct=quantize(np.sqrt(a[:,:,[3,0]].transpose(2,0,1)))
        assert np.array_equal(img[i],direct),keys[i]
        refs[i]=medians(img[i])
        hashes.append(digest(img[i].tobytes()))
        if i % 100 == 0:
            check_median(img[i],refs[i])
    hist = [np.bincount(img[:,p].ravel(),minlength=256).tolist() for p in range(2)]
    assert hist == record['pixel_hist_vv_vh']
    return refs, keys, hashes, dict(full_chips_tiff_checked=len(keys), histogram_checked=True)

def build(root):
    report = dict(shape='image, block_y, block_x, polarization',channels=['vv','vh'],
                  transform='median(expm1(uint8/24)) per block; no masking',splits={})
    arrays = {}
    seen = set()
    for sp in (*FOLDERS,'external'):
        a,keys,hashes,extra = dssdd(root) if sp=='external' else ossdd(sp,root)
        assert not seen.intersection(keys)
        seen.update(keys)
        assert np.isfinite(a).all() and (a>=0).all() and a.dtype==np.float32
        if SIZES[sp]: assert len(a)==SIZES[sp]
        arrays[sp]=a
        report['splits'][sp]=dict(shape=list(a.shape),dtype=str(a.dtype),order_sha256=digest('\n'.join(keys).encode()),
                                 ordered_pixels_sha256=digest(''.join(hashes).encode()),refs_sha256=digest(a.tobytes()),
                                 zero_count_by_pol=(a==0).sum((0,1,2)).tolist(),
                                 percentiles_1_50_99=np.percentile(a,[1,50,99],axis=(0,1,2)).tolist(),**extra)
        print(sp,len(a),extra,flush=True)
    assert sum(map(len,arrays.values()))==2067
    dst=HERE/'refs.npz'
    temp=HERE/'refs.partial'
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    with np.load(temp,allow_pickle=False) as r:
        assert r.files==list(arrays)
        for k,v in arrays.items():
            np.testing.assert_array_equal(v,r[k])
    temp.replace(dst)
    report.update(file_sha256=digest(dst.read_bytes()),script_sha256=digest(Path(__file__).read_bytes()),total=len(seen),bytes=dst.stat().st_size)
    (HERE/'refs_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('saved',report['bytes'],report['file_sha256'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(r'D:\SAR datasetS'))
    build(parser.parse_args().root)
