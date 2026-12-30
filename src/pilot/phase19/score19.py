"""Incremental CPU scoring for Phase 19. All scores are in percentage points.

python -B score19.py new blind --seeds 3407 42
python -B score19.py --require-all

Jobs are selected by split and seed. The tables include all valid cached jobs
still present in --preds. Only seeds with both VV and VH enter the averages.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np

HERE = Path(__file__).resolve().parent
P15 = HERE.parent / "phase15"
PROFILES = HERE.parents[2] / "profiles8"
if (HERE.parent / "profiles8").is_dir():
    PROFILES = HERE.parent / "profiles8"
sys.path.insert(0, str(P15))
import scores as scorer

SPLITS = ("new", "blind", "external", "rescaled")
SEEDS = (3407, 42, 123, 2026, 827)
POLS = ("vv", "vh")
AP = scorer.AP


def inputs(seed, split, pol):
    if split in ("external", "rescaled"):
        cache = P15 / "external_cache"
        labels = cache / "external.json"
        archive = cache / ("rescaled.npz" if split == "rescaled" else "compact.npz")
        key = f"{seed}_{pol}"
    else:
        labels = PROFILES / f"{split}.json"
        archive = PROFILES / f"s{seed}.npz"
        key = f"{split}_{pol}_d"
    with np.load(archive, allow_pickle=False) as z:
        full = z[key]
    raw = labels.read_bytes()
    rows = json.loads(raw.decode("utf-8-sig"))
    if full.shape != (len(rows), 50, 5) or not np.isfinite(full).all():
        raise ValueError(f"bad proposal array {archive}:{key}")
    return full, rows, raw


def evaluate(job, data, full, rows):
    seed, split, pol = job
    buf = io.BytesIO(data)
    with np.load(buf, allow_pickle=False) as z:
        if "raw" in z.files:
            if not np.array_equal(z["raw"], full[full[:, :, 4] >= .05, :4]):
                raise ValueError(f"{job} raw is reserved for the original boxes")
            buf = io.BytesIO()
            np.savez(buf, **{k: z[k] for k in z.files if k != "raw"})
    buf.seek(0)
    # Phase 15 emits the native 256-grid edge diagnostic for DSSDD only.
    alias = "external" if split == "rescaled" else split
    _, tables = scorer.evaluate(seed, alias, pol, full, rows, buf)
    if split != alias:
        for records in tables.values():
            for row in records:
                row["split"] = split
    return tables


def fingerprint(job, data, full, labels):
    h = hashlib.sha256(repr(job).encode())
    for p in (Path(__file__), Path(scorer.__file__), Path(scorer.metrics.__file__)):
        h.update(p.read_bytes())
    h.update(labels)
    h.update(full.tobytes())
    h.update(data)
    return h.hexdigest()


def process(task):
    job, path, cache, requested, force = task
    data = path.read_bytes()
    full, rows, labels = inputs(*job)
    signature = fingerprint(job, data, full, labels)
    if cache.is_file() and not (force and requested):
        obj = json.loads(cache.read_text(encoding="utf8"))
        if obj["signature"] == signature:
            return "cached", obj["tables"]
    if not requested:
        return "pending", None
    tables = evaluate(job, data, full, rows)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(signature=signature, tables=tables),
                              allow_nan=False), encoding="utf8")
    tmp.replace(cache)
    return "scored", tables


def export(path, keys, rows):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = row["split"], row["mode"], row["rounded"], row["seed"]
        pairs[key][row["pol"]] = [row[k] for k in AP]
    by_seed = []
    means = defaultdict(list)
    for (sp, mode, rnd, seed), pols in sorted(pairs.items()):
        if set(pols) != set(POLS):
            continue
        values = np.mean(list(pols.values()), axis=0)
        means[sp, mode, rnd].append((seed, values))
        by_seed.append(dict(split=sp, mode=mode, rounded=rnd, seed=seed,
                            **dict(zip(AP, values))))
    averages = []
    for (sp, mode, rnd), entries in sorted(means.items()):
        seeds, vals = zip(*entries)
        sd = np.std(vals, axis=0, ddof=1) if len(vals) > 1 else ("",) * 3
        averages.append(dict(split=sp, mode=mode, rounded=rnd, n_seeds=len(seeds),
                             complete=int(set(seeds) == set(SEEDS)),
                             seeds=" ".join(map(str, seeds)),
                             **dict(zip(AP, np.mean(vals, axis=0))),
                             **{k+"_sd": v for k, v in zip(AP, sd)}))
    return by_seed, averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="*", metavar="split", help=", ".join(SPLITS))
    parser.add_argument("--seeds", "--seed", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--preds", type=Path, default=HERE / "preds")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--require-all", action="store_true", help="require all selected files and identical methods")
    args = parser.parse_args()
    splits = args.splits or SPLITS
    if set(splits) - set(SPLITS):
        parser.error("unknown split")
    out = args.out
    cache = out / "score19_cache"
    tasks = []
    missing = []
    for split in SPLITS:
        for seed in SEEDS:
            for pol in POLS:
                key = f"pred_{seed}_{split}_{pol}"
                path = args.preds / (key + ".npz")
                target = cache / (key + ".json")
                selected = seed in args.seeds and split in splits
                if path.is_file() and path.stat().st_size:
                    if selected or target.is_file():
                        tasks.append(((seed, split, pol), path, target, selected, args.force))
                elif selected:
                    missing.append(path.name)
    if args.require_all and missing:
        parser.error(f"{len(missing)} missing, starting with {missing[0]}")
    if not any(t[3] for t in tasks):
        parser.error("no completed predictions for selected jobs")
    cache.mkdir(parents=True, exist_ok=True)
    all_scores = []
    split_rows = defaultdict(list)
    methods = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task, (status, tables) in zip(tasks, pool.map(process, tasks)):
            (seed, sp, pol), path, _, selected, _ = task
            print(path.name, status, flush=True)
            if tables is None:
                continue
            names = {r["mode"] for r in tables["scores"]}
            if args.require_all and selected and names != methods.setdefault(sp, names):
                raise ValueError(f"methods mismatch in {path}")
            all_scores.extend(tables["scores"])
            for name, values in tables.items():
                split_rows[sp, name].extend(values)
    for (sp, name), records in split_rows.items():
        dest = f"edges_{sp}_native.csv" if name == "native" else f"{name}_{sp}.csv"
        export(out / dest, scorer.TABLES["edges" if name == "native" else name], records)
    by_seed, averages = summarize(all_scores)
    export(out / "all_scores.csv", scorer.TABLES["scores"], all_scores)
    export(out / "per_seed.csv", ("split", "mode", "rounded", "seed", *AP), by_seed)
    export(out / "averages.csv", ("split", "mode", "rounded", "n_seeds", "complete",
                                  "seeds", *AP, *(k+"_sd" for k in AP)), averages)
    print(f"{len(all_scores)} score rows, {len(missing)} missing archives. Paired seeds only.")
    print(f"{'split':10} {'method':25} {'n':>3} {'AP50':>8} {'AP75':>8} {'AP50:95':>8}")
    for r in averages:
        if r["rounded"] == 0 and r["split"] in splits:
            print(f"{r['split']:10} {r['mode']:25} {r['n_seeds']:3d} "
                  f"{r['ap50']:8.3f} {r['ap75']:8.3f} {r['map5095']:8.3f}")


if __name__ == "__main__":
    main()
