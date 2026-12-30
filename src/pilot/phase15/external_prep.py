"""Rebuild the frozen Phase 15 DSSDD test inputs on CPU, from the project root."""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", NUMEXPR_NUM_THREADS="1")
import numpy as np
import tifffile
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
P4, P5 = PILOT / "phase4/runs", PILOT / "phase5/crops"
OUT = HERE / "external_cache"
if not (PILOT / "phase13/cache").is_dir():
    raise RuntimeError("Phase 13 cache directory is required before importing its renderer")
sys.path.insert(0, str(PILOT))
from phase4 import external
from phase13.prepare_inputs import render, SEEDS
from prepare import preprocess


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def put(path, content):
    tmp = path.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(path)


def require(check, detail):
    if not check:
        raise ValueError(detail)


def images(report):
    """Phase 4 detector normalization only for auditing. Native features use Phase 9."""
    root = external.ROOT
    hbb, obb = [root / "annotations" / fmt / "test" for fmt in ("HorizontalBox", "RotatableBox")]
    files = sorted((root / "originalTIF/test").glob("*.tif"))
    keys = {f.stem for f in files}
    require(len(files) == len(keys) == 380, "Unexpected official DSSDD test set")
    for folder in (hbb, obb):
        require(keys == {f.stem for f in folder.glob("*.xml")}, str(folder))
    pix = np.ones((len(files), 512, 512, 3), dtype=np.uint8)
    rows, full, pooled, quantized = [], set(), set(), set()
    lowstd, mags = np.zeros(2, int), np.zeros((2, 256), np.int64)
    source = hashlib.sha256()
    for i, f in enumerate(files):
        rows.append(external._row(f.stem, hbb, obb))
        for file in (f, hbb / (f.stem + ".xml"), obb / (f.stem + ".xml")):
            source.update(file.relative_to(root).as_posix().encode() + b"\0" + bytes.fromhex(sha(file)))
        t = tifffile.imread(f, maxworkers=1)
        require(t.shape == (256, 256, 4) and t.dtype == np.float32 and np.isfinite(t).all(), f)
        vv, vh = t[:, :, 3], t[:, :, 0]
        require((vv >= 0).all() and (vh >= 0).all() and not np.array_equal(vv, vh), f)
        require((t[:, :, 1] ** 2 + t[:, :, 2] ** 2 <= vv * vh * (1 + 1e-5)).all(), f)
        detector, small = [], []
        for j, power in enumerate((vv, vh)):
            detector.append(external._preprocess(power))
            amp = np.sqrt(power).repeat(2, 0).repeat(2, 1)
            small.append(preprocess(amp))
            x = np.log1p(amp.clip(0))
            lowstd[j] += x.std() < .1
            pix[i, :, :, j] = np.rint(24 * x).clip(0, 255).astype("u1")
            mags[j] += np.bincount(pix[i, ::2, ::2, j].ravel(), minlength=256)
        full.add(hashlib.sha256(np.stack(detector).tobytes()).hexdigest())
        pooled.add(hashlib.sha256(np.stack(small).tobytes()).hexdigest())
        quantized.add(hashlib.sha256(pix[i].tobytes()).hexdigest())
    require(len(full) == len(pooled) == len(quantized) == len(rows), "Duplicate test views")
    require(rows == read(P4 / "external.json") == read(P5 / "external.json"), "Frozen order or boxes changed")
    require(sum(len(r["boxes"]) for r in rows) == 1203, "Box count changed")
    ids = {r["key"] for r in rows}
    indices = [PILOT / "cache/index.json"] + [P4 / (s + ".json") for s in ("cal", "holdout", "fresh", "new", "blind")]
    for f in indices:
        src = read(f)
        require(ids.isdisjoint(r["key"] for r in src), ("key overlap", f))
        require(pooled.isdisjoint(r["sha"] for r in src), ("256px paired image overlap", f))
        report["disjoint_ossdd"][str(f.relative_to(PILOT))] = len(src)
    known = [r["scene"] for r in rows if r["scene"] != external.UNKNOWN]
    support = read(P5 / "external_support.json")["rows"]
    require(ids.isdisjoint(r["key"] for r in support), "Support key overlap")
    require(full.isdisjoint(r["sha"] for r in support), "Support image overlap")
    shared = set(known).intersection(r["scene"] for r in support)
    report.update(ordered_raw_and_xml_sha256=source.hexdigest(), low_std_vv_vh=lowstd.tolist(),
                  pixel_hist_vv_vh=mags.tolist(), known_chips=len(known), known_products=len(set(known)),
                  shared_support_products=len(shared), shared_support_chips=sum(s in shared for s in known),
                  support_chips=len(support), chips=len(rows), boxes=sum(len(r["boxes"]) for r in rows))
    put(OUT / "external.json", (P5 / "external.json").read_bytes())
    print("Test images ready", len(rows), "low std", lowstd.tolist(), flush=True)
    return torch.from_numpy(pix).permute(0, 3, 1, 2)


def build_seed(seed, img, report):
    data, audits = {}, {}
    prev = P4 / f"external_{seed}.npz"
    with np.load(prev) as hard:
        for pol in ("vv", "vh"):
            src = P5 / f"external_{seed}_{pol}.npz"
            with np.load(src) as archive:
                full = archive["d"]
                require(full.shape == (380, 50, 5) and full.dtype == np.float32 and np.isfinite(full).all(), src)
                require(np.array_equal(full, hard["hard_" + pol]), ("Candidate mismatch", src))
                mask = full[:, :, 4] >= .05
                idx = torch.from_numpy(np.where(mask)[0]).long()
                d = torch.from_numpy(full[mask])
                require(len(d) == len(archive["patch"]), ("Patch count mismatch", src))
            p = torch.cat([render(img, ix, b) for ix, b in zip(idx.split(96), d.split(96))])
            require(p.shape == (len(d), 32, 32, 8) and p.dtype == torch.float16, "Bad feature shape")
            require(all(torch.isfinite(chunk).all() for chunk in p.split(96)), "Non-finite features")
            data[pol] = dict(full=torch.from_numpy(full), d=d, idx=idx, p=p)
            audits[pol] = dict(selected=len(d), source_sha256=sha(src),
                               full_sha256=hashlib.sha256(full.tobytes()).hexdigest(),
                               active_vv_vh=[int((p[..., j] > 0).sum()) for j in (6, 7)])
            print(seed, pol, len(d), flush=True)
    dest = OUT / f"external_{seed}.pt"
    tmp = dest.with_suffix(".part")
    torch.save(data, tmp)
    restored = torch.load(tmp, map_location="cpu", weights_only=True)
    for pol, item in data.items():
        for key, tensor in item.items():
            require(torch.equal(tensor, restored[pol][key]), ("Round trip", seed, pol, key))
    tmp.replace(dest)
    report["seeds"][str(seed)] = dict(phase4_sha256=sha(prev), output_sha256=sha(dest), size=dest.stat().st_size, **audits)


def main():
    OUT.mkdir(exist_ok=True)
    report = dict(torch=torch.__version__, numpy=np.__version__, disjoint_ossdd={}, seeds={},
                  render_sha256=sha(PILOT / "phase13/prepare_inputs.py"), prep_sha256=sha(Path(__file__)))
    img = images(report)
    for seed in SEEDS:
        build_seed(seed, img, report)
    report["labels_sha256"] = sha(OUT / "external.json")
    put(OUT / "manifest.json", json.dumps(report, indent=2).encode())
    print("DONE", sum(r["size"] for r in report["seeds"].values()), flush=True)


if __name__ == "__main__":
    main()
