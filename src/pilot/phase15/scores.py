"""CPU scoring for frozen Phase 15 predictions. Usage: python scores.py new blind external.

One row per seed, method and proposal source. AP is in percentage points.
As in Phase 13, rounded=1 means snapping *selected* coordinates to the
512-pixel working grid. Edges are measured on this same grid. DSSDD is
upsampled 2x, so edges_external_native.csv separately uses 256-native pixels.
The DSSDD_unknown scene is a pooled group with no known product identifier.
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
import metrics

SPLITS = ("new", "blind", "external")
AP = ("ap50", "ap75", "map5095")
KEYS = ("seed", "mode", "split", "pol")
TABLES = {
    "scores": KEYS + ("rounded",) + AP,
    "scenes": KEYS + ("scene", "images", "targets") + AP,
    "edges": KEYS + ("group", "edges", "mae_px", "grid"),
    "audit": KEYS + ("rounded", "positive", "selected", "fallback"),
}


def frozen_matches(d, images, gt):
    """As in paper_focus/edge_audit.py, fix 1:1 matches on raw boxes only."""
    picked, truth = [], []
    for i, boxes in enumerate(gt):
        if not len(boxes):
            continue
        used = np.zeros(len(boxes), bool)
        ids = np.flatnonzero(images == i)
        for j in ids[np.argsort(-d[ids, 4], kind="stable")]:
            a = d[j, :4]
            overlap = np.minimum(a[2:], boxes[:, 2:]) - np.maximum(a[:2], boxes[:, :2])
            inter = np.maximum(0, overlap).prod(1)
            union = np.prod(a[2:] - a[:2]) + np.prod(boxes[:, 2:] - boxes[:, :2], 1) - inter
            iou = inter / union
            iou[used] = -1
            k = iou.argmax()
            if iou[k] >= .30:
                used[k] = True
                picked.append(j)
                truth.append(boxes[k])
    return np.array(picked, dtype=int), np.asarray(truth, dtype=float).reshape(-1, 4)


def edge_errors(d, coords, matches, scale):
    ids, truth = matches
    interior = (truth > 0) & (truth < 64)
    dist = (truth - d[ids, :4]) * np.array([-1, -1, 1, 1]) * scale
    err = abs(coords[ids] - truth) * scale
    for group, select in (("outside", (dist >= 1) & (dist < 3)),
                          ("inside", (dist <= -1) & (dist > -3)),
                          ("near", abs(dist) < 1)):
        mask = select & interior
        yield dict(group=group, edges=int(mask.sum()), grid=64 * scale,
                   mae_px=float(err[mask].mean()) if mask.any() else "")


def replace_boxes(full, selected, q, rounded):
    if q.shape != (int(selected.sum()), 4):
        raise ValueError(f"expected {selected.sum()} boxes, got {q.shape}")
    coords = np.rint(q * 8) / 8 if rounded else q
    valid = np.isfinite(coords).all(1) & (coords[:, 2:] > coords[:, :2]).all(1)
    valid &= (coords >= 0).all(1) & (coords <= 64).all(1)
    pred = full.copy()
    pred[selected, :4] = np.where(valid[:, None], coords, full[selected, :4])
    if not np.array_equal(pred[:, :, 4], full[:, :, 4]):
        raise ValueError("confidence changed")
    return pred, int((~valid).sum())


def score(pred, gt):
    result = metrics.score(pred, gt)
    return {k: 100 * result[k] for k in AP}


def evaluate(seed, split, pol, full, labels, path):
    selected = full[:, :, 4] >= .05
    d = full[selected]
    gt = [np.asarray(r["boxes"], dtype=float).reshape(-1, 4) for r in labels]
    groups = {}
    for i, row in enumerate(labels):
        if row.get("scene"):
            groups.setdefault(row["scene"], []).append(i)
    fixed = frozen_matches(d, np.where(selected)[0], gt)
    tables = {name: [] for name in TABLES}
    if split == "external":
        tables["native"] = []
    with np.load(path, allow_pickle=False) as models:
        names = sorted(models.files)
        if not names or "raw" in names or len(set(names)) != len(names):
            raise ValueError(f"expected unique methods without raw in {path}")
        for mode in ["raw"] + names:
            key = dict(seed=seed, mode=mode, split=split, pol=pol)
            q = d[:, :4] if mode == "raw" else models[mode]
            for rounded in (0, 1):
                pred, nbad = replace_boxes(full, selected, q, rounded)
                positive = [x[x[:, 4] > 0] for x in pred]
                tables["scores"].append(dict(**key, rounded=rounded, **score(positive, gt)))
                tables["audit"].append(dict(**key, rounded=rounded, positive=sum(map(len, positive)),
                                            selected=len(d), fallback=nbad))
                if rounded:
                    continue
                for scene, ids in groups.items():
                    targets = [gt[i] for i in ids]
                    ap = score([positive[i] for i in ids], targets)
                    tables["scenes"].append(dict(**key, scene=scene, images=len(ids),
                                                 targets=sum(map(len, targets)), **ap))
                for table, scale in (("edges", 8), ("native", 4)):
                    if table in tables:
                        tables[table].extend(dict(**key, **row) for row in
                                             edge_errors(d, pred[selected, :4], fixed, scale))
    return names, tables


def write_tables(split, results):
    names = results[0][0]
    if any(modes != names for modes, _ in results):
        raise ValueError(f"inconsistent method lists across {split} archives")
    for table in results[0][1]:
        path = BASE / (f"{table}_{split}.csv" if table != "native" else "edges_external_native.csv")
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=TABLES["edges" if table == "native" else table])
            writer.writeheader()
            for _, data in results:
                writer.writerows(data[table])
        temp.replace(path)
    print(split, len(names) + 1, "methods including raw,", len(results), "runs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="*", metavar="split", help="new, blind, external (default all)")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    splits = args.splits or SPLITS
    if set(splits) - set(SPLITS):
        parser.error("choose splits from new, blind, external")
    # Do not load torch or the large image tensors into the scoring workers.
    from shared import RUN, SEEDS, read, rows
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in splits:
            labels = rows(split)
            jobs = []
            for seed in SEEDS:
                paths = {p: RUN / f"pred_{seed}_{split}_{p}.npz" for p in ("vv", "vh")}
                for path in paths.values():
                    if not path.is_file():
                        raise FileNotFoundError(path)
                inputs = read(split, seed)
                for pol, path in paths.items():
                    item = inputs[pol]
                    full = item["full"].numpy()
                    kept = full[:, :, 4] >= .05
                    if (len(full) != len(labels) or not np.isfinite(full).all() or
                            not np.array_equal(full[kept], item["d"].numpy()) or
                            not np.array_equal(np.where(kept)[0], item["idx"].numpy())):
                        raise ValueError(f"proposal order mismatch: {path}")
                    jobs.append(pool.submit(evaluate, seed, split, pol, full, labels, path))
                del inputs, item
            write_tables(split, [j.result() for j in jobs])


if __name__ == "__main__":
    main()
