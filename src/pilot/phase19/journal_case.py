"""Export one real DSSDD test proposal for journal illustrations, on CPU.

The example is the highest-scoring frozen VV proposal (seed 3407), selected
before applying the refiner. No annotations are read. All unqualified boxes
are xyxy pixel edges on the native 256 grid. Use extent=(0,256,256,0) when
displaying scene images and extent=(0,32,32,0) for the ROI-aligned chip.
Array dimensions use y,x,channel and the first two channels are VV,VH.
The leading two dimensions of the view arrays are q first and z second.
"""

from pathlib import Path
from hashlib import sha256
import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import tifffile
import torch

import reference
import tta
import prepare_inputs
from build_refs import medians, quantize
from common import BASE, HERE, load, loadnet
from radiometry import inputs

OUT = HERE.parents[2] / "papers" / "figures_journal" / "data" / "case.npz"
DATA = Path(os.environ.get("SAR_DATA_ROOT", r"D:\SAR datasetS"))
SEED, POL = 3407, "vv"


def display(x):
    """Contrast stretch only for plotting. Preserve numerical inputs separately."""
    low, high = np.percentile(x, [1., 99.8], axis=(0, 1))
    return np.clip((x - low) / np.maximum(high - low, 1e-8), 0., 1.).astype("f4")


@torch.inference_mode()
def extract():
    directory = BASE / "external_cache"
    stream = load(directory / f"external_{SEED}.pt")[POL]
    full = stream["full"].numpy()
    keep = full[:, :, 4] >= .05
    np.testing.assert_array_equal(stream["d"].numpy(), full[keep])
    np.testing.assert_array_equal(stream["idx"].numpy(), np.where(keep)[0])
    k = int(stream["d"][:, 4].argmax())
    i, slot = (int(a[k]) for a in np.where(keep))
    d, p = stream["d"][k:k+1], stream["p"][k:k+1]
    with np.load(directory / "compact.npz", allow_pickle=False) as compact:
        np.testing.assert_array_equal(compact[f"{SEED}_{POL}"], full)
        assert sha256(stream["p"].numpy().tobytes()).hexdigest() == str(compact[f"h{SEED}_{POL}"])
        image = compact["img"][i]
    files = sorted((DATA / "DSSDD" / "originalTIF" / "test").glob("*.tif"))
    assert len(files) == len(full) == 380
    raw = tifffile.imread(files[i], maxworkers=1)
    assert raw.shape == (256, 256, 4)
    scene_amp = np.sqrt(raw[:, :, [3, 0]])
    np.testing.assert_array_equal(quantize(scene_amp).transpose(2, 0, 1), image)
    # Repeat pixels exactly as in phase15/external_prep.py. The aligned
    # 32-by-32 tensor must match the frozen cache bit for bit.
    native = torch.from_numpy(image).repeat_interleave(2, 1).repeat_interleave(2, 2)
    expanded = torch.cat([native, torch.ones_like(native[:1])], 0)[None]
    assert torch.equal(prepare_inputs.render(expanded, torch.tensor([0]), d), p)

    ref = reference.REFS["external"][i]
    np.testing.assert_array_equal(ref, medians(image))
    ref = torch.from_numpy(ref).reshape(1, 64, 2)
    g, ok, fallback = reference.scene(ref, d)
    assert not fallback.item()
    grid = torch.arange(4, 64, 8)
    xy = torch.cartesian_prod(grid, grid).flip(1).float()
    refs = torch.cat([xy - 4, xy + 4], 1) * 4
    center = (d[0, :2] + d[0, 2:4]) / 2
    wh = d[0, 2:4] - d[0, :2]
    crop = torch.cat([center - wh, center + wh]) * 4
    expected_ok = ((xy - center).abs() >= wh + 4.25).any(1) & (ref[0] > 0).all(1)
    assert torch.equal(expected_ok, ok[0])
    blocks = refs[ok[0]]
    assert ((blocks[:, 2:] <= crop[:2]) | (blocks[:, :2] >= crop[2:])).any(1).all()
    x, bg, v = inputs(p, d, "cpu")
    u = (torch.arange(32) + .5) / 16 - 1
    valid = v[0, :, :, 0]
    ring = (torch.maximum(u.abs()[:, None], u.abs()[None, :]) >= .6875) & valid
    assert valid.all() and ring.sum() >= 16
    assert torch.equal(x[0][ring].median(0).values, bg[0])
    amp, b = x.expm1(), bg.expm1()
    anchor = reference.anchor(SEED, "cpu")
    sample = p, d, stream["full"][i:i+1], ref
    grids = [tta.make_center(sample, SEED, "cpu", q)[0][0] for q in tta.C]
    tensors = torch.stack(grids)
    den = g * torch.exp(tta.C[:, None, None] + tta.Z[None, :, None])
    gain = anchor / den.clamp_min(1e-8)
    # Cross-check all eight channels independently of tta.make_center.
    scaled = torch.log1p(amp * gain[:, :, None, None, :])
    scaled_bg = torch.log1p(b * gain)
    delta = (scaled - scaled_bg[:, :, None, None, :]).clamp(-3, 5)
    bounded = ((delta - .12) / 2).clamp(0, 1)
    encoded = torch.cat([scaled - 4.5, delta, bounded.amin(-1, keepdim=True),
                         bounded.amax(-1, keepdim=True), bounded], -1)
    assert torch.equal(tensors, (encoded * v).half())
    net = loadnet("nobin", SEED, "cpu")
    predictions = torch.stack([net(plane[None], d)[0] for plane in tensors.flatten(0, 1)])
    predictions = predictions.reshape(5, 5, 4)
    result, n_fallback, _, _ = tta.predict(sample, SEED, net, "cpu")
    assert n_fallback == 0
    np.testing.assert_array_equal(predictions[2, 2].numpy(), result["baseline"][0])
    np.testing.assert_array_equal(predictions.mean((0, 1)).numpy(), result["mean"][0])
    scene_log = np.log1p(scene_amp)
    selected = full[i, keep[i]]
    proposal = d[0, :4] * 4
    view_boxes = predictions * 4
    center_box = view_boxes[2, 2]
    mean_box = view_boxes.mean((0, 1))

    def to_chip(box):
        return (box - crop[:2].repeat(2)) * 32 / (crop[2:] - crop[:2]).repeat(2)

    torch.testing.assert_close(to_chip(proposal), torch.tensor([8., 8., 24., 24.]), atol=1e-5, rtol=0)
    return dict(
        key=f"DSSDD_{files[i].stem}", seed=SEED, pol=POL, score=d[0, 4],
        scene_index=i, proposal_slot=slot, cache_row=k, proposal64=d[0, :4],
        scene=display(scene_log.mean(-1)), scene_pol=display(scene_log), scene_amp=scene_amp,
        scene_codes=image.transpose(1, 2, 0), boxes=selected[:, :4]*4, scores=selected[:, 4],
        proposal=proposal, crop=crop, proposal_chip=to_chip(proposal),
        chip=display(x[0].numpy()), chip_log=x[0], chip_amp=amp[0], raw_tensor=p[0],
        valid=valid, ring=ring, refs=refs, eligible=ok[0], ref_amp=ref[0],
        q=tta.C, z=tta.Z, anchor=anchor, b=b[0], g=g[0], gain=gain,
        scaled_log=scaled, scaled_bg_log=scaled_bg, tensors=tensors, tensor=tensors[2, 2],
        channels=["VV log - 4.5", "VH log - 4.5", "VV delta", "VH delta",
                  "min u", "max u", "VV u", "VH u"],
        center_box=center_box, mean_box=mean_box, view_boxes=view_boxes,
        center_chip=to_chip(center_box), mean_chip=to_chip(mean_box), view_chips=to_chip(view_boxes),
    )


if __name__ == "__main__":
    data = {k: np.asarray(v) for k, v in extract().items()}
    assert all(np.isfinite(v).all() for v in data.values() if v.dtype.kind != "U")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    with np.load(OUT, allow_pickle=False) as archive:
        for name, arr in data.items():
            np.testing.assert_array_equal(archive[name], arr)
    print(OUT)
    print("Eligible blocks", data["eligible"].sum(), "ring samples", data["ring"].sum())
    for name in ("key", "score", "proposal", "crop", "g", "b", "anchor", "center_box",
                 "mean_box", "center_chip", "mean_chip"):
        print(name, data[name])
