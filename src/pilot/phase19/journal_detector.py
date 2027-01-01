"""Reproduce the SSDD detector diagnostics from the archived server run.

Run with the original ssdd_detector_subset.zip and server_sota/ present.
Pass --replay to re-run the checkpoint on CPU. CPU predictions are stored
separately from reported server metrics. No prior chart is used as input.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SERVER = ROOT / "server_sota"
SUBSET = ROOT / "ssdd_detector_subset.zip"
OUT = ROOT / "papers" / "figures_journal"
DATA = OUT / "data"
META = json.loads((SERVER / "metrics.json").read_text(encoding="utf-8-sig"))
WEIGHTS = SERVER / META["checkpoint"]
REPLAY = DATA / "detector_cpu.json"
SPLITS = DATA / "detector_split_overlap.json"
BLUE, TEAL, ORANGE = "#265B88", "#087F78", "#C76225"
SLATE, GRID, INK = "#738696", "#DCE3E8", "#172632"
FONT, WIDTH, DISPLAY = "Times New Roman", 6.82, 0.25


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def images(z, split):
    return sorted(s for s in z.namelist() if s.startswith(f"SSDD/images/{split}/")
                  and s.lower().endswith(".jpg"))


def annotation(name):
    return name.replace("/images/", "/labels/")[:-4] + ".txt"


def overlap():
    """Check the actual bytes in the transfer ZIP, matching labels by image ID."""
    DATA.mkdir(parents=True, exist_ok=True)
    result = {"archive_sha256": digest(SUBSET)}
    with ZipFile(SUBSET) as z:
        ids, keys = {}, set(z.namelist())
        for split in ("train", "val", "test"):
            files = images(z, split)
            ids[split] = {sha256(z.read(f)).hexdigest() for f in files}
            lab = [annotation(f) for f in files if annotation(f) in keys]
            result[split] = dict(images=len(files), unique=len(ids[split]), labels=len(lab),
                                 rows=sum(len(z.read(f).strip().splitlines()) for f in lab))
        for a, b in (("val", "train"), ("test", "train"), ("test", "val")):
            result[a + "_in_" + b] = len(ids[a] & ids[b])
        for split in ("val", "test"):
            result[split + "_labeled_in_train"] = sum(
                sha256(z.read(f)).hexdigest() in ids[split] and annotation(f) in keys
                for f in images(z, "train"))
    SPLITS.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result, flush=True)
    assert result["test"]["images"] == META["test_images"]
    assert result["test"]["rows"] == META["test_instances"]


def replay():
    """Replay the same split, batch size, input size and validator on CPU."""
    import ultralytics
    from ultralytics.models.yolo.detect.val import DetectionValidator
    assert ultralytics.__version__ == META["ultralytics"]
    samples = {}

    class Recorder(DetectionValidator):
        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            for i, pred in enumerate(preds):
                b = self._prepare_batch(i, batch)
                pred = self._prepare_pred(pred)
                scale = self.scale_preds(pred, b)
                tp = self._process_batch(pred, b)["tp"][:, 0]
                sample = {"size_hw": list(b["ori_shape"]), "annotations": len(b["cls"]),
                          "boxes_xyxy": scale["bboxes"].tolist(), "confidence": pred["conf"].tolist(),
                          "matched_iou50": tp.tolist()}
                samples[Path(b["im_file"]).stem] = sample

    with TemporaryDirectory(prefix="ssdd_replay_") as tmp:
        root = Path(tmp).resolve()
        (root / "SSDD/images/val").mkdir(parents=True)
        with ZipFile(SUBSET) as z:
            for name in images(z, "test"):
                for s in (name, annotation(name)):
                    p = root / s
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(z.read(s))
        data = root / "ssdd.yaml"
        data.write_text(f"path: {(root/'SSDD').as_posix()}\ntrain: images/train\n"
                        "val: images/val\ntest: images/test\nnames:\n  0: ship\n", encoding="utf8")
        model = ultralytics.YOLO(WEIGHTS)
        result = model.val(validator=Recorder, data=str(data), split="test", imgsz=META["imgsz"],
                           batch=META["batch"], device="cpu", workers=0, project=str(root),
                           name="ssdd_replay", plots=False, verbose=False)
        curves = {k: np.asarray(getattr(result.box, k)).ravel().tolist()
                  for k in ("px", "p_curve", "r_curve", "f1_curve", "prec_values")}
        report = dict(checkpoint_sha256=digest(WEIGHTS), archive_sha256=digest(SUBSET),
                      ultralytics=ultralytics.__version__, device="cpu", split="test",
                      batch=META["batch"], imgsz=META["imgsz"], results=result.results_dict,
                      curves=curves, samples=samples)
        assert len(samples) == META["test_images"]
        assert sum(v["annotations"] for v in samples.values()) == META["test_instances"]
        print(report["results"], flush=True)
        REPLAY.write_text(json.dumps(report, indent=2), encoding="utf8")


def style():
    for weight in ("normal", "bold"):
        findfont(FontProperties(family=FONT, weight=weight), fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": FONT, "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
        "pdf.use14corefonts": False, "image.composite_image": False,
        "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": "black", "axes.titlepad": 6, "axes.labelsize": 9,
        "axes.labelcolor": INK, "axes.edgecolor": SLATE, "axes.linewidth": .55,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.formatter.useoffset": False, "axes.unicode_minus": True,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .55, "ytick.major.width": .55,
        "legend.fontsize": 9, "legend.frameon": False, "legend.handlelength": 1.05,
        "legend.handletextpad": .28, "legend.columnspacing": .7,
        "grid.color": GRID, "grid.linewidth": .55, "figure.dpi": 144,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "savefig.bbox": None,
    })


def save(fig, out, stem):
    fig.canvas.draw()
    for ext in ("pdf", "png"):
        fig.savefig(out / (stem + "." + ext), dpi=400, bbox_inches=None)
    plt.close(fig)


def panel(fig, x, w, y, h, title):
    fh = fig.get_figheight()
    ax = fig.add_axes((x / WIDTH, y / fh, w / WIDTH, h / fh))
    ax.grid(True)
    ax.set_title(title)
    return ax


def training(out, tr):
    with (SERVER / "yolo11s_ssdd-6_results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    assert epochs == list(range(1, META["epochs"] + 1))
    fig = plt.figure(figsize=(WIDTH, 2.55))
    spec = [
        ("Training loss", [("train/box_loss", "Box"), ("train/cls_loss", "Cls"),
                           ("train/dfl_loss", "DFL")]),
        ("Validation (%)", [("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall")]),
        ("Validation AP (%)", [("metrics/mAP50(B)", "AP50"), ("metrics/mAP50-95(B)", "AP50:95")]),
    ]
    for j, (title, fields) in enumerate(spec):
        ax = panel(fig, .224 + j * 2.31, 1.87, .68, 1.54, f"({chr(97+j)})  {tr(title)}")
        for (key, name), color, line in zip(fields, [BLUE, TEAL, ORANGE], ["-", "--", "-."]):
            scores = np.array([float(r[key]) for r in rows]) * (100 if j else 1)
            ax.plot(epochs, scores, lw=1.28, color=color, ls=line, label=tr(name))
        ax.set(xlim=(1, 50), xticks=(1, 10, 20, 30, 40, 50),
               ylim=(0, 103 if j else 5.35), yticks=range(0, 101, 25) if j else range(6))
        ax.set_xlabel(tr("Epoch"), labelpad=2)
        ax.legend(loc="upper center", ncol=len(fields), bbox_to_anchor=(.5, -.29),
                  borderaxespad=0, borderpad=0)
    save(fig, out, "exp_detector_training_v2")


def diagnostic(out, tr, replayed):
    fig = plt.figure(figsize=(WIDTH, 2.48))
    a = panel(fig, .77, 1.45, .64, 1.51, "(a)  " + tr("Server scores (%)"))
    b = panel(fig, 2.72, 1.73, .64, 1.51, "(b)  " + tr("Precision at IoU 0.50 (%)"))
    c = panel(fig, 4.97, 1.73, .64, 1.51, "(c)  " + tr("Score curves (%)"))
    vals = [META[k] * 100 for k in ("precision", "recall", "mAP50", "mAP50_95")]
    a.grid(False)
    a.grid(axis="x")
    a.set(yticks=range(4), yticklabels=[tr(s) for s in ("Precision", "Recall", "AP50", "AP50:95")],
          ylim=(3.55, -.55), xlim=(0, 114), xticks=(0, 25, 50, 75, 100))
    for i, (v, color) in enumerate(zip(vals, [BLUE, TEAL, ORANGE, ORANGE])):
        tint = .74 + .26 * np.array(mpl.colors.to_rgb(color))
        a.barh(i, v, height=.55, facecolor=tint, edgecolor=color, lw=.85)
        a.text(v + 2.4, i, f"{v:.2f}", ha="left", va="center",
               bbox=dict(facecolor="white", edgecolor="none", pad=.25))
    ticks = (0, 25, 50, 75, 100)
    curves = replayed["curves"]
    xx = np.asarray(curves["px"])
    yy = 100 * np.asarray(curves["prec_values"])
    b.fill_between(100 * xx, yy, color=TEAL, alpha=.11, lw=0)
    b.plot(100 * xx, yy, lw=1.35, color=TEAL)
    b.set(xlim=(0, 100), xticks=ticks, ylim=(0, 104), yticks=ticks)
    b.set_xlabel(tr("Recall (%)"), labelpad=2)
    # The validator fills precision with 1 to the right of the largest
    # detection score. Omit this interval, where no boxes are retained.
    max_score = max(max(row["confidence"], default=0) for row in replayed["samples"].values())
    valid = xx <= max_score
    for key, name, color, ls in [("p_curve", "Precision", BLUE, "-"),
                                 ("r_curve", "Recall", TEAL, "--"),
                                 ("f1_curve", "F1", ORANGE, "-.")]:
        c.plot(xx[valid], 100 * np.asarray(curves[key])[valid], color=color, ls=ls, lw=1.25, label=tr(name))
    c.set(ylim=(0, 104), yticks=ticks, xlim=(0, max_score), xticks=(0, .2, .4, .6))
    c.set_xlabel(tr("Confidence"), labelpad=2)
    fig.legend(*c.get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.5, .013), borderaxespad=0, borderpad=.1, handlelength=1.65,
               columnspacing=1.8)
    save(fig, out, "exp_detector_test_v2")


def gt_boxes(z, file, size):
    """Convert normalized SSDD quadrilaterals to the validator's axis-aligned targets."""
    for row in z.read(annotation(file)).decode().strip().splitlines():
        cat, *coords = map(float, row.split())
        assert cat == 0 and len(coords) == 8
        points = np.array(coords).reshape(-1, 2) * np.asarray(size)
        yield (*points.min(0), *points.max(0))


def cases(out, tr, replayed):
    # Preserve the four examples from the frozen, sorted diagnostic split.
    ordered = sorted(replayed["samples"])
    assert len(ordered) == 46
    ids = [ordered[k] for k in (17, 22, 25, 45)]
    fig = plt.figure(figsize=(WIDTH, 2.98))
    with ZipFile(SUBSET) as z:
        for i, sid in enumerate(ids):
            file = f"SSDD/images/test/{sid}.jpg"
            with Image.open(BytesIO(z.read(file))) as img:
                sar = np.asarray(img.convert("L"))
            h, w = sar.shape
            pred = replayed["samples"][sid]
            assert pred["size_hw"] == [h, w]
            target = list(gt_boxes(z, file, (w, h)))
            assert len(target) == pred["annotations"]
            det = [box for box, score in zip(pred["boxes_xyxy"], pred["confidence"]) if score >= DISPLAY]
            x0 = .018 + i * 1.712
            fig.text((x0 + .824) / WIDTH, .945, f"({chr(97 + i)})  {len(target)} {tr('GT')}  /  {len(det)} {tr('pred.')}",
                     fontsize=10, color="black", weight="bold", ha="center", va="center")
            for j, (boxes, color) in enumerate(((target, ORANGE), (det, TEAL))):
                ax = fig.add_axes((x0/WIDTH, (1.51-1.215*j)/2.98, 1.648/WIDTH, 1.17/2.98))
                ax.imshow(sar, cmap="gray", vmin=0, vmax=255, extent=(0, w, h, 0),
                          interpolation="none", aspect="equal")
                ax.axis("off")
                for x1, y1, x2, y2 in boxes:
                    for lw, ink in ((1.78, "white"), (1.08, color)):
                        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, lw=lw,
                                               facecolor="none", edgecolor=ink))
                ax.set(xlim=(0, w), ylim=(h, 0))
    handles = [Rectangle((0, 0), 1, 1, edgecolor=c, lw=1.15, facecolor="none", label=tr(s))
               for c, s in [(ORANGE, "Annotation"), (TEAL, "Prediction")]]
    fig.legend(handles=handles, ncols=2, loc="lower center", bbox_to_anchor=(.5, .013),
               borderaxespad=0, borderpad=.1, columnspacing=2.2, handletextpad=.55)
    save(fig, out, "exp_detector_cases")


def plot_all(out=OUT, tr=lambda s: s):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    replayed = json.loads(REPLAY.read_text(encoding="utf8"))
    assert replayed["archive_sha256"] == digest(SUBSET)
    assert replayed["checkpoint_sha256"] == digest(WEIGHTS)
    training(out, tr)
    diagnostic(out, tr, replayed)
    cases(out, tr, replayed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Refresh CPU validation data.")
    args = parser.parse_args()
    overlap()
    if args.replay or not REPLAY.exists():
        replay()
    style()
    plot_all()
