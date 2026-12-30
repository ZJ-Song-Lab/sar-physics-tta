"""One-pass localization with train-only tangential strip interventions.

See additional.md for the frozen four-arm comparison. No evaluation labels
are used. All arms use identical initial parameters, order and augmentations.
"""
import argparse
import time

import torch
from torch import nn
import torch.nn.functional as F

from shared import (RUN, SEEDS, absolute, check, load, lossfn, safe, save,
                    to_frame, train_data)

MODES = ('aux_direct', 'aux_direction', 'aux_gain', 'aux_shuffle')
EPOCHS, BATCH = 24, 256


def _block(a, b, kernel=3, stride=1, activate=True):
    layers = [nn.Conv2d(a, b, kernel, stride, kernel//2, bias=False),
              nn.BatchNorm2d(b)]
    if activate:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(_block(64, 64), _block(64, 64, activate=False))

    def forward(self, x):
        return F.silu(x + self.body(x))


class AxialCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(_block(8, 24), _block(24, 64, stride=2),
                                   Residual(), Residual(), _block(64, 16, 1))
        self.readout = nn.Sequential(nn.Linear(2*2*16*16 + 3, 192), nn.SiLU(),
                                     nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 4))

    def relative(self, p, d):
        with torch.autocast('cuda', dtype=torch.float16, enabled=p.is_cuda):
            h = self.trunk((p if p.is_cuda else p.float()).permute(0, 3, 1, 2))
        h = h.float()
        x = torch.stack([torch.cat((h.mean(k), h.amax(k)), 1).flatten(1)
                         for k in (2, 3)], 1)
        wh = (d[:, 2:4] - d[:, :2]).clamp_min(1e-5).log()
        geom = torch.stack((wh, wh.flip(1), 2*d[:, 4:5].expand_as(wh)-1), 2)
        out = self.readout(torch.cat((x, x.flip(1), geom), -1))
        center = .5 + .45 * out[..., 0].tanh()
        radius = .5 * (.4 * out[..., 1]).clamp(-1.75, 1.5).exp()
        aux = out[..., 2:].transpose(1, 2).flatten(1)
        return torch.stack((center-radius, center+radius), 2), aux

    def forward(self, p, d):
        coords, _ = self.relative(p, d)
        return absolute(coords, d).clamp(0, 64)


def strip_maps():
    """Eight source index maps. Slot modulo four gives L,T,R,B."""
    source = torch.arange(32*32).view(32, 32)
    middle = slice(8, 24)
    sides = [(middle, slice(0, 8)), (slice(0, 8), middle),
             (middle, slice(24, 32)), (slice(24, 32), middle)]
    maps = []
    for delta in (-6, 6):
        for side, region in enumerate(sides):
            q = source.clone()
            q[region] = source[region].roll(delta, dims=side % 2)
            maps.append(q.flatten())
    return torch.stack(maps)


def _slots(n, dev):
    # Every stratum has at least two samples, even in the last batch.
    if n < 16:
        raise ValueError('Need at least two candidates per side and displacement')
    r = torch.arange(n)
    tag = r % 8
    perm = torch.where(r+8 < n, r+8, tag)
    assert (perm != r).all() and torch.equal(perm.sort().values, r)
    assert torch.equal(tag[perm], tag)
    return (strip_maps()[tag].unsqueeze(-1).to(dev),
            (tag % 4).unsqueeze(-1).to(dev), perm.to(dev))


def _parts(net, x, box, gt, target, direction, slots):
    mapping, side, perm = slots
    shifted = x.flatten(1, 2).gather(1, mapping.expand(-1, -1, 8)).view_as(x)
    refs = box.repeat(2, 1)
    pred, aux = net.relative(torch.cat((x, shifted)), refs)
    task = lossfn(pred, target.repeat(2, 1, 1))
    with torch.no_grad():
        clean, moved = absolute(pred, refs).clamp(0, 64).chunk(2)
        diff = (moved - gt).abs() - (clean - gt).abs()
        delta = (8*diff.gather(1, side)).clamp(-4, 4)
    z = aux[:len(x)].gather(1, side)
    cls = F.binary_cross_entropy_with_logits(z, direction.gather(1, side))
    gain = F.smooth_l1_loss(z, delta, beta=.15)
    placebo = F.smooth_l1_loss(z, delta[perm], beta=.15)
    return torch.stack((task, cls, gain, placebo))


def _path(seed, mode):
    return RUN / f'aux_{seed}_{mode}.pt'


def load_models(seed, dev):
    models = {}
    for mode in MODES:
        record = load(_path(seed, mode))
        assert record['mode'] == mode and record['seed'] == seed
        net = AxialCNN()
        net.load_state_dict(record['state'])
        models[mode] = net.to(dev, memory_format=torch.channels_last).eval()
    return models


def train(p, d, t, seed, dev, modes=MODES):
    check(dev)
    n = len(d)
    assert p.shape == (n, 32, 32, 8) and d.shape == (n, 5) and t.shape == (n, 4)
    assert (d[:, 2:4] > d[:, :2]).all() and torch.isfinite(t).all()
    p = p.to(dev)
    d, t = d.float().to(dev), t.float().to(dev)
    target = to_frame(t, d).reshape(-1, 2, 2).transpose(1, 2)
    direction = ((t-d[:, :4])*d.new_tensor([-1., -1., 1., 1.]) > 0).float()
    rng = torch.Generator().manual_seed(seed + 8271)
    # If a tail were very small, distribute it over the last two batches.
    sizes = [BATCH]*(n//BATCH)
    if n % BATCH:
        sizes.append(n % BATCH)
        if len(sizes) > 1 and sizes[-1] < 16:
            sizes[-2:] = [BATCH-16, 16+sizes[-1]]
    slots = {size: _slots(size, dev) for size in set(sizes)}
    orders = [torch.randperm(n, generator=rng).to(dev).split(sizes)
              for _ in range(EPOCHS)]
    last_check = time.monotonic()
    for mode in modes:
        start = time.monotonic()
        torch.manual_seed(seed + 9911)
        net = AxialCNN().to(dev, memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001,
                                fused=p.is_cuda)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, .00015)
        weights = torch.tensor([1., 0., 0., 0.])
        if mode != 'aux_direct':
            weights[MODES.index(mode)] = .1
        weights = weights.to(dev)
        hist = []
        print('start', seed, mode, dev, n, flush=True)
        for epoch, batches in enumerate(orders, 1):
            if time.monotonic() - last_check > 3:
                check(dev)
                last_check = time.monotonic()
            total = torch.zeros(4, device=dev)
            for ix in batches:
                losses = _parts(net, p[ix], d[ix], t[ix], target[ix],
                                direction[ix], slots[len(ix)])
                loss = torch.dot(losses, weights)
                opt.zero_grad(set_to_none=True)
                (loss * 64).backward()
                for w in net.parameters():
                    w.grad.mul_(1/64)
                nn.utils.clip_grad_norm_(net.parameters(), 3.)
                opt.step()
                total += losses.detach() * len(ix)
            schedule.step()
            hist.append(total/n)
            if epoch % 6 == 0:
                assert torch.stack(hist).isfinite().all(), (seed, mode, epoch)
                print(seed, mode, dev, epoch, round(float(hist[-1][0]), 5),
                      round(time.monotonic()-start, 1), flush=True)
        history = torch.stack(hist).cpu()
        record = dict(seed=seed, mode=mode, device=str(dev), n=n, batch=BATCH,
                      loss=(history @ weights.cpu()).tolist(), parts=history.tolist(),
                      weights=weights.cpu().tolist(), seconds=time.monotonic()-start,
                      state={k: v.cpu() for k, v in net.state_dict().items()})
        save(record, _path(seed, mode))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    for seed in args.seeds:
        def missing():
            return [mode for mode in MODES if not _path(seed, mode).is_file()]
        if not missing():
            continue
        p, d, t, _ = train_data(seed)
        safe(lambda dev: train(p, d, t, seed, dev, missing()))
        del p, d, t


if __name__ == '__main__':
    main()
