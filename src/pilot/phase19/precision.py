"""DSSDD input precision ablation for the frozen consistent head, local CPU only.
Run: python -B -u code/pilot/phase19/precision.py
A completed pipeline for one (seed, proposal source, polarization) is the resume unit.
"""
import os
import sys
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", SAR_CPU="1", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMEXPR_NUM_THREADS="1")
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from itertools import product
import numpy as np
import tifffile
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
from archived import earlier, _full, P15, HERE, SEEDS
sys.path.insert(0, str(P15))
import exposure
import prepare_inputs as prep
import scores

BASE = P15 / "external_cache"
DETAIL = HERE / "precision.csv"
MEANS = HERE / "precision_means.csv"
SOURCES = ("external", "rescaled")
POLS = ("vv", "vh")
PIPES = ("u8", "float32", "pre_u8")
VIEWS = ("corrected", "flag")
TARGETS = tuple(product(SEEDS, SOURCES, POLS, PIPES))
AP = scores.AP


def load_inputs():
    rows = json.loads((BASE / 'external.json').read_text(encoding='utf-8-sig'))
    root = Path(os.getenv("SAR_DATA_ROOT", r"D:\SAR datasetS")) / "DSSDD/originalTIF/test"
    files = sorted(root.glob("*.tif"))
    assert len(files) == 380 and ['DSSDD_' + p.stem for p in files] == [r['key'] for r in rows]
    gt = [np.asarray(r['boxes'], np.float64).reshape(-1, 4) for r in rows]
    amp = np.empty((380, 2, 256, 256), np.float32)
    for i, p in enumerate(files):
        a = tifffile.imread(p, maxworkers=1)
        amp[i] = np.sqrt(a[:, :, [3, 0]].transpose(2, 0, 1))
    assert np.isfinite(amp).all()
    med = np.median(amp, axis=(2, 3), keepdims=True)
    assert (med > 0).all(), np.sum(med <= 0)
    fp = 24 * np.log1p(amp)
    assert fp.dtype == np.float32
    u8 = np.rint(fp).clip(0, 255).astype(np.uint8)
    with np.load(BASE / 'compact.npz') as z:
        assert np.array_equal(u8, z['img'])
    print("TIFF validation OK, count", len(files), "minimum median", med.min(), flush=True)
    return gt, amp, med, {"u8": torch.from_numpy(u8), "float32": torch.from_numpy(fp)}


def render(src, ix, d):
    # Tile only needed chips. ROIAlign and all later casts follow phase 13 unchanged.
    pieces = []
    for idx, b in zip(ix.split(96), d.split(96)):
        ids, local = idx.unique(return_inverse=True)
        z = src[ids].repeat_interleave(2, 2).repeat_interleave(2, 3)
        im = torch.cat([z, torch.ones_like(z[:, :1])], 1)
        pieces.append(prep.render(im, local, b))
    return torch.cat(pieces)


def save(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def means(rows):
    bykey = {(int(r['seed']), r['split'], r['pol'], r['pipeline'], r['view']): r for r in rows}
    out = []
    for s, p, v in product(SOURCES, PIPES, VIEWS):
        for pol in (*POLS, "both"):
            pols = POLS if pol == "both" else (pol,)
            seeds = [i for i in SEEDS if all((i, s, k, p, v) in bykey for k in pols)]
            if not seeds:
                continue
            one = dict(split=s, pol=pol, pipeline=p, view=v, seeds=len(seeds))
            for m in AP:
                def get(i, k, a, b):
                    return float(bykey[i, s, k, a, b][m])
                def avg(i, a, b):
                    return np.mean([get(i, k, a, b) for k in pols])
                vv = np.array([avg(i, p, v) for i in seeds])
                baseline = np.array([avg(i, "u8", v) for i in seeds])
                old = np.array([avg(i, "u8", "flag") for i in seeds])
                one[m] = vv.mean()
                one[m+"_vs_u8_same_view"] = (vv-baseline).mean()
                one[m+"_vs_u8_flag"] = (vv-old).mean()
                one[m+"_wins_same_view"] = int(np.sum(vv > baseline))
            out.append(one)
    if out:
        save(MEANS, out)


def infer(net, p, d):
    return torch.cat([net(a, b) for a, b in zip(p.split(256), d.split(256))])


@torch.inference_mode()
def run():
    rows = []
    if DETAIL.exists():
        with DETAIL.open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
    done = {(int(r['seed']), r['split'], r['pol'], r['pipeline'], r['view']) for r in rows}
    assert 2*len(TARGETS) >= len(rows) == len(done)
    means(rows)
    pending = [k for k in TARGETS if not all((*k, v) in done for v in VIEWS)]
    if not pending:
        print("Already complete", len(rows))
        return
    gt, amp, med, src = load_inputs()
    prev = None
    for seed, sp, pol, pipeline in pending:
        t0 = perf_counter()
        if seed != prev:
            net = exposure.AxialCNN()
            net.load_state_dict(exposure.load(P15/"exposure"/f"consistent_{seed}.pt")["state"])
            net.eval().to("cpu", memory_format=torch.channels_last)
            ref = exposure.load(P15/"radiometry"/f"stats_{seed}.pt")[0].expm1().numpy().reshape(1, 2, 1, 1)
            pre = amp * (ref / med)
            np.log1p(pre, out=pre)
            pre *= 24
            np.rint(pre, out=pre)
            src["pre_u8"] = torch.from_numpy(pre.clip(0, 255).astype(np.uint8))
            del pre
            prev = seed
            print("Seed", seed, "reference", ref.flatten(), flush=True)
        full = _full(seed, sp, pol)
        assert len(full) == len(gt)
        keep = full[:, :, 4] >= .05
        idx = torch.from_numpy(np.where(keep)[0]).long()
        d = torch.from_numpy(full[keep])
        p = render(src[pipeline], idx, d)
        h = hashlib.sha256(p.numpy()).hexdigest()
        if pipeline == "u8" and sp == "external":
            with np.load(BASE / "compact.npz") as z:
                assert h == str(z[f"h{seed}_{pol}"])
        raw, corr, flag = exposure.views(p, d, seed, "cpu")
        qc = infer(net, corr, d)
        qf = qc.clone()
        if (~flag).any():
            qf[~flag] = infer(net, raw[~flag], d[~flag])
        assert qc.isfinite().all() and qf.isfinite().all()
        del p, raw, corr

        def evaluate(q):
            pred, fallback = scores.replace_boxes(full, keep, q, False)
            return scores.score([x[x[:, 4] > 0] for x in pred], gt), fallback

        result = {}
        for view, pred in zip(VIEWS, (qc.numpy(), qf.numpy())):
            ap, fb = evaluate(pred)
            line = dict(seed=seed, split=sp, pol=pol, pipeline=pipeline, view=view,
                        images=len(gt), selected=len(d), flag_count=int(flag.sum()), fallback=fb,
                        **ap, roi_sha256=h, archived_mae_64="", archived_maxerr_64="")
            line.update({"archive_"+m: "" for m in AP})
            line.update({"delta_archive_"+m: "" for m in AP})
            if pipeline == "u8" and view == "flag":
                old = earlier(seed, sp, pol)["consistent"]
                archived, _ = evaluate(old)
                err = np.abs(pred-old)
                line.update(archived_mae_64=float(err.mean()), archived_maxerr_64=float(err.max()))
                for m in AP:
                    line["archive_"+m] = archived[m]
                    line["delta_archive_"+m] = ap[m]-archived[m]
            rows.append(line)
            result[view] = round(ap["map5095"], 4)
        save(DETAIL, rows)
        means(rows)
        print(len(rows)//2, '/', len(TARGETS), seed, sp, pol, pipeline, "flags",
              int(flag.sum()), '/', len(d), result, round(perf_counter()-t0, 1), "s", flush=True)
    assert len(rows) == 2 * len(TARGETS)


if __name__ == "__main__":
    run()
