"""Single-class HBB evaluation on post-NMS detections in a shared coordinate frame."""
import numpy as np


_IOU = np.linspace(0.50, 0.95, 10)
_RECALL = np.linspace(0.0, 1.0, 101)


def _boxes(x, width):
    x = np.asarray(x, dtype=np.float64)
    if x.shape == (0,):
        return x.reshape(0, width)
    if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"expected finite [N,{width}] input")
    if width == 5 and ((x[:, 4] < 0) | (x[:, 4] > 1)).any():
        raise ValueError("scores must be probabilities in [0,1]")
    if width == 4 and (x[:, 2:4] <= x[:, :2]).any():
        raise ValueError("ground truth boxes need positive width and height")
    return x


def _match(d, g):
    """Greedy matches for one image, descending confidence, independent at each IoU."""
    hits = np.zeros((len(d), len(_IOU)), dtype=bool)
    if not len(d) or not len(g):
        return hits
    lo = np.maximum(d[:, None, :2], g[None, :, :2])
    hi = np.minimum(d[:, None, 2:4], g[None, :, 2:4])
    inter = np.maximum(hi - lo, 0).prod(axis=2)
    area_d = np.maximum(d[:, 2:4] - d[:, :2], 0).prod(axis=1)
    area_g = (g[:, 2:4] - g[:, :2]).prod(axis=1)
    iou = inter / (area_d[:, None] + area_g[None, :] - inter)
    # Reverse column order so an exact IoU tie uses the last GT, as in COCO.
    iou = iou[:, ::-1]
    used = np.zeros((len(_IOU), len(g)), dtype=bool)
    for i in np.flatnonzero(iou.max(axis=1) >= _IOU[0]):
        best = np.where(used, -1.0, iou[i]).argmax(axis=1)
        hit = (iou[i, best] >= _IOU) & ~used[np.arange(len(_IOU)), best]
        hits[i] = hit
        used[hit, best[hit]] = True
    return hits


def score(pred, gt):
    """Score lists of [x1,y1,x2,y2,probability] and [x1,y1,x2,y2] arrays.

    AP uses all supplied detections and 101-point interpolated precision.
    Calibration and operating metrics use score >= 0.10 and IoU >= 0.50.
    Empty denominators return zero. ECE and Brier are undefined in practice
    when no detections pass the cutoff, so ignore them in that case.
    """
    if len(pred) != len(gt):
        raise ValueError("prediction and ground truth image counts must agree")
    total = 0
    probs, hits = [], []
    for detections, targets in zip(pred, gt):
        d, g = _boxes(detections, 5), _boxes(targets, 4)
        total += len(g)
        if len(d):
            d = d[np.argsort(-d[:, 4], kind="stable")]
            probs.append(d[:, 4])
            hits.append(_match(d, g))
    metrics = dict(ap50=0., ap75=0., map5095=0., ece=0., brier=0., precision=0., recall=0.)
    if not probs:
        return metrics
    conf = np.concatenate(probs)
    order = np.argsort(-conf, kind="stable")
    conf = conf[order]
    matched = np.concatenate(hits)[order].T
    if total:
        tp = np.cumsum(matched, axis=1)
        precision = tp / np.arange(1, len(conf) + 1)
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        ap = []
        for rc, pr in zip(tp / total, envelope):
            idx = np.searchsorted(rc, _RECALL, side="left")
            ap.append(pr[idx[idx < len(conf)]].sum() / len(_RECALL))
        metrics.update(ap50=float(ap[0]), ap75=float(ap[5]), map5095=float(np.mean(ap)))
    n = int(np.count_nonzero(conf >= 0.10))
    if n:
        truth = matched[0, :n]
        residual = conf[:n] - truth
        bins = np.minimum((conf[:n] * 15).astype(int), 14)
        gap = np.bincount(bins, weights=residual, minlength=15)
        metrics.update(precision=float(truth.mean()), recall=float(truth.sum() / max(total, 1)),
                       ece=float(np.abs(gap).sum() / n), brier=float(np.mean(residual**2)))
    return metrics
