"""Single-pass student ablations. Only the training loss varies between arms.

teacher_box is the OOF blended box in detector units. teacher_gain is signed
improvement in original pixels in L,T,R,B order. No teacher is used at inference.
"""
import time
import torch
from torch import nn
import torch.nn.functional as F
from shared import RUN, absolute, check, load, lossfn, save, to_frame

MODES = ('stu_direct', 'stu_box_kd', 'stu_gain_kd', 'stu_shuffle_kd')
EPOCHS, BATCH = 18, 256


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a, b, stride=1):
            return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False),
                                 nn.BatchNorm2d(b), nn.SiLU())
        self.trunk = nn.Sequential(block(8, 8), block(8, 16, 2),
                                   block(16, 16), block(16, 16, 2))
        # Axis sharing and coordinate representation follow the frozen teacher.
        self.head = nn.Sequential(nn.Linear(2 * 8 * 16 + 3, 64), nn.SiLU(),
                                  nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 4))

    def relative(self, p, d):
        with torch.autocast('cuda', dtype=torch.float16, enabled=p.is_cuda):
            h = self.trunk((p if p.is_cuda else p.float()).permute(0, 3, 1, 2))
        h = h.float()
        x = torch.stack((h.mean(2), h.mean(3)), 1).flatten(2)
        size = (d[:, 2:4] - d[:, :2]).clamp_min(1e-5).log()
        geom = torch.stack((size, size.flip(1), 2*d[:, 4:5].expand_as(size)-1), 2)
        out = self.head(torch.cat((x, x.flip(1), geom), -1))
        center = .5 + .45 * out[..., 0].tanh()
        radius = .5 * (.4 * out[..., 1]).clamp(-1.75, 1.5).exp()
        gain = out[..., 2:].transpose(1, 2).flatten(1).clamp(-4, 4)
        return torch.stack((center-radius, center+radius), 2), gain

    def forward(self, p, d):
        coord, gain = self.relative(p, d)
        return absolute(coord, d).clamp(0, 64), gain


def _path(mode, seed):
    return RUN / f'{mode}_{seed}.pt'


def load_students(seed, dev):
    models = {}
    for mode in MODES:
        data = load(_path(mode, seed))
        assert (data['mode'], data['seed']) == (mode, seed)
        net = Student()
        net.load_state_dict(data['state'])
        models[mode] = net.to(dev, memory_format=torch.channels_last).eval()
    return models


def train_students(p, d, t, teacher_box, teacher_gain, seed, dev):
    """Fit all four arms from the same initial weights and minibatch order."""
    count = len(d)
    assert count and p.shape == (count, 32, 32, 8) and d.shape == (count, 5)
    assert (d[:, 2:4] > d[:, :2]).all()
    for v in (t, teacher_box, teacher_gain):
        assert v.shape == (count, 4) and torch.isfinite(v).all()
    check(dev)
    # Force fresh tensors for labels that came from torch.inference_mode().
    p = p.detach().clone().to(dev)
    d, t, tb, tg = (v.detach().clone().to(dev, dtype=torch.float32)
                    for v in (d, t, teacher_box, teacher_gain))
    valid = (tb[:, 2:] > tb[:, :2]).all(1, keepdim=True)
    n_fallback = int((~valid).sum())
    tb = torch.where(valid, tb, d[:, :4])
    label = to_frame(t, d).reshape(-1, 2, 2).transpose(1, 2)
    soft = to_frame(tb, d).reshape(-1, 2, 2).transpose(1, 2)
    gain = tg.clamp(-4, 4)
    # A fixed row permutation keeps the joint four-side distribution intact.
    perm = torch.randperm(count, generator=torch.Generator().manual_seed(seed+4901))
    placebo = gain[perm.to(dev)]
    rng = torch.Generator().manual_seed(seed + 2701)
    orders = [torch.randperm(count, generator=rng).to(dev) for _ in range(EPOCHS)]
    result = {}
    last_check = time.monotonic()
    for mode in MODES:
        start = time.monotonic()
        torch.manual_seed(seed + 9911)
        net = Student().to(dev, memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001,
                                fused=p.is_cuda)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, .00015)
        gain_label = placebo if mode == 'stu_shuffle_kd' else gain
        history = []
        for order in orders:
            if time.monotonic() - last_check > 3:
                check(dev)
                last_check = time.monotonic()
            total = torch.zeros((), device=dev)
            for ix in order.split(BATCH):
                pred, value = net.relative(p[ix], d[ix])
                loss = lossfn(pred, label[ix])
                if mode != 'stu_direct':
                    loss = loss + .5 * F.smooth_l1_loss(pred, soft[ix], beta=.05)
                if mode in ('stu_gain_kd', 'stu_shuffle_kd'):
                    loss = loss + .2 * F.smooth_l1_loss(value, gain_label[ix], beta=.15)
                opt.zero_grad(set_to_none=True)
                (loss * 64).backward()
                for w in net.parameters():
                    w.grad.mul_(1/64)
                nn.utils.clip_grad_norm_(net.parameters(), 3.)
                opt.step()
                total += loss.detach() * len(ix)
            sched.step()
            history.append(total / count)
        history = torch.stack(history).cpu()
        assert torch.isfinite(history).all(), (mode, seed)
        result[mode] = net.eval()
        record = dict(state={k: v.cpu() for k, v in net.state_dict().items()},
                      mode=mode, seed=seed, device=str(dev), n=count,
                      n_fallback=n_fallback, loss=history.tolist(), batch=BATCH,
                      seconds=time.monotonic()-start)
        save(record, _path(mode, seed))
        print(mode, seed, dev, count, round(float(history[-1]), 5),
              round(record['seconds'], 2), flush=True)
    return result
