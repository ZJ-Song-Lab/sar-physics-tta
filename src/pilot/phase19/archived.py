"""Re-use archived refinements in candidate-major order. CPU only, no label access on import."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
P15 = HERE.parent / 'phase15'
ROOT = HERE.parent if (HERE.parent / 'profiles8').exists() else HERE.parents[2]
SEEDS = (3407, 42, 123, 2026, 827)
SPLITS = ('new', 'blind', 'external', 'rescaled')
KEYS = ('source', 'ratio', 'consistent', 'clean2')


def _full(seed, sp, pol):
    if sp in ('external', 'rescaled'):
        path = P15 / 'external_cache' / ('compact.npz' if sp == 'external' else 'rescaled.npz')
        key = f'{seed}_{pol}'
    else:
        path = ROOT / 'profiles8' / f's{seed}.npz'
        key = f'{sp}_{pol}_d'
    with np.load(path, allow_pickle=False) as z:
        return z[key]


def _sources(sp):
    if sp == 'rescaled':
        return [('rescaled', 'external', dict(source='frozen_orig', ratio='ratio',
                                             consistent='consistent', clean2='clean2'))]
    return [('radiometry', sp, dict(source='source', ratio='ratio')),
            ('exposure', sp, dict(consistent='consistent', clean2='clean2'))]


def earlier(seed, sp, pol):
    """Return the stored [M,4] arrays for full[full[:,:,4] >= .05], before rounding."""
    if sp not in SPLITS or pol not in ('vv', 'vh') or int(seed) not in SEEDS:
        raise ValueError((seed, sp, pol))
    seed = int(seed)
    full = _full(seed, sp, pol)
    expected = (int((full[:, :, 4] >= .05).sum()), 4)
    out = {}
    for folder, split, names in _sources(sp):
        path = P15 / folder / f'pred_{seed}_{split}_{pol}.npz'
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as z:
            for name, key in names.items():
                if key not in z.files:
                    continue
                q = z[key]
                if q.shape != expected or not np.isfinite(q).all():
                    raise ValueError((path, key, q.shape, expected))
                out[name] = q
    return out


def _check():
    """Replay the original APs using the exact score mask and proposal row order."""
    import csv
    import json
    import sys
    sys.path.insert(0, str(P15))
    import scores
    count = 0
    max_error = 0.
    for sp in SPLITS:
        n = 0
        path = (ROOT / 'profiles8' / f'{sp}.json' if sp in ('new', 'blind')
                else P15 / 'external_cache' / 'external.json')
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
        gt = [np.asarray(r['boxes'], np.float64).reshape(-1,4) for r in rows]
        for seed in SEEDS:
            for pol in ('vv','vh'):
                full = _full(seed, sp, pol)
                keep = full[:,:,4] >= .05
                out = earlier(seed, sp, pol)
                assert tuple(out) == KEYS
                n += int(keep.sum())
                if sp != 'rescaled':
                    with np.load(P15/'exposure'/f'pred_{seed}_{sp}_{pol}.npz') as z:
                        np.testing.assert_array_equal(z['frozen_orig'], out['source'])
                for folder, split, names in _sources(sp):
                    with (P15/folder/f'scores_{split}.csv').open(encoding='utf8') as f:
                        ref = {r['mode']: r for r in csv.DictReader(f)
                               if int(r['seed']) == seed and r['pol'] == pol and r['rounded']=='0'}
                    for name,key in names.items():
                        pred,_ = scores.replace_boxes(full, keep, out[name], False)
                        result = scores.score([a[a[:,4]>0] for a in pred], gt)
                        err = max(abs(x-float(ref[key][k])) for k,x in result.items())
                        assert err < 1e-6, (sp,seed,pol,key,err)
                        count += 1
                        max_error = max(err,max_error)
        print(sp,n,'proposals',flush=True)
    print('Replayed',count,'method rows, max AP error',max_error)


if __name__ == '__main__':
    _check()
