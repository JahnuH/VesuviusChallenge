"""Fine-tune ink_9um on one sheet, changing only one part. Loss, augmentation and normalisation are villa's.
usage: train.py ARM LR SEED STEPS OUT scroll:sheet[,sheet] [--smoke] [--shift]"""

import sys, json, time, math, torch, numpy as np
from concurrent.futures import ThreadPoolExecutor
from common import *
from vesuvius.ink_detection.data.augmentations import build_augmentations
from vesuvius.ink_detection.training.losses import LabelSmoothedDCAndBCELoss
from vesuvius.models.utilities.mps_conv3d import speed_up_3d_convs_on_mps

BATCH, WARM, WD, CLIP = 16, 200, 3e-5, 1.0


def choose(m, arm):
    for p in m.parameters():
        p.requires_grad_(False)
    if arm == "full":
        ps = list(m.parameters())
    elif arm == "decoder":
        ps = [p for n, p in m.named_parameters() if ".shared_encoder." not in n and "depth_fusion" not in n]
    elif arm == "stem":
        ps = [p for n, p in m.named_parameters() if "depth_fusion" in n]
    elif arm == "norm":
        ps = [
            p
            for x in m.modules()
            if isinstance(x, (torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d))
            for p in x.parameters(recurse=False)
        ]
    else:
        raise SystemExit("unknown arm " + arm)
    print(
        arm,
        "groups",
        sorted({".".join(n.split(".")[:3]) for n, p in m.named_parameters() if any(p is q for q in ps)}),
        flush=True,
    )
    ps = list({id(p): p for p in ps}.values())
    [p.requires_grad_(True) for p in ps]
    return ps


def inner(sup, seed=0):
    """Every fifth 256 px block of the training sheet is kept back to choose the learning rate."""
    yy, xx = np.nonzero(sup)
    b = np.unique((yy // 256) * 1000 + xx // 256)
    r = np.random.default_rng(seed).permutation(b)[: max(1, len(b) // 5)]
    v = np.zeros_like(sup)
    for u in r:
        v[u // 1000 * 256 : (u // 1000 + 1) * 256, u % 1000 * 256 : (u % 1000 + 1) * 256] = True
    return v & sup


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    arm, lr, seed, steps, out, src = a[0], float(a[1]), int(a[2]), int(a[3]), a[4], a[5]
    smoke = "--smoke" in sys.argv
    shift = "--shift" in sys.argv
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    c, m, I = model(CKPT)
    P = c.patch_size
    if smoke:
        data = [
            (
                rng.integers(0, 255, (21, 900, 900)).astype("u1"),
                rng.random((900, 900)) > 0.75,
                np.ones((900, 900), bool),
            )
        ]
    else:
        sc, ks = src.split(":")
        data = [load(sc, k)[:3] for k in ks.split(",")]
        if sc == "1447":
            data = [
                (v[::-1].copy(), i, s) for v, i, s in data
            ]  # PHerc1447 layers are read reversed, as its authors state
    sets = []
    for v, ink, sup in data:
        if shift:
            ink = np.roll(ink, (150, 150), (0, 1)) & sup
        va = inner(sup)
        tr = sup & ~va
        t = [
            (y, x)
            for y in range(0, v.shape[1] - P, P // 4)
            for x in range(0, v.shape[2] - P, P // 4)
            if tr[y : y + P, x : x + P].mean() > 0.05
        ]
        sets.append((v, ink, tr, va, t))
    aug = build_augmentations("default", (17, P, P), rotation_axes=(0,))
    ps = choose(m, arm)
    before = {n: p.detach().cpu().clone() for n, p in m.named_parameters()}
    m.train()
    speed_up_3d_convs_on_mps(m, "mps")
    opt = torch.optim.SGD(ps, lr=lr, momentum=0.99, nesterov=True, weight_decay=WD)
    loss = LabelSmoothedDCAndBCELoss(
        bce_kwargs={},
        soft_dice_kwargs={"label_smoothing": 0.0},
        weight_dice=0.25,
        weight_ce=1.0,
        use_ignore_label=True,
        bce_label_smoothing=0.5,
    )

    def sample(sd):
        r = np.random.default_rng(sd)
        v, ink, tr, _, t = sets[r.integers(len(sets))]
        y, x = t[r.integers(len(t))]
        y = int(np.clip(y + r.integers(-16, 17), 0, v.shape[1] - P))
        x = int(np.clip(x + r.integers(-16, 17), 0, v.shape[2] - P))
        z = int(r.integers(0, 5))
        im = (
            torch.as_tensor(
                np.asarray(
                    I.normalize_flat_patch(v[z : z + 17, y : y + P, x : x + P].copy(), c.preprocessing)
                )
            )
            .float()
            .reshape(1, 17, P, P)
        )
        f = lambda q: torch.from_numpy(
            np.broadcast_to(q[y : y + P, x : x + P], (17, P, P)).astype("f4")
        ).unsqueeze(0)
        d = aug({"image": im, "inklabels": f(ink), "supervision_mask": f(tr)}, seed=int(r.integers(2**31)))
        return d["image"], d["inklabels"][:, 8] > 0.5, d["supervision_mask"][:, 8] > 0.5

    log = []
    t0 = time.time()
    ex = ThreadPoolExecutor(6)
    nxt = lambda s: [ex.submit(sample, (seed, s, j)) for j in range(BATCH)]
    q = [nxt(0), nxt(1), nxt(2)]
    for s in range(steps):
        b = [f.result() for f in q.pop(0)]
        q.append(nxt(s + 3))
        X, L, M = [torch.stack(z).to("mps") for z in zip(*b)]
        for g in opt.param_groups:
            g["lr"] = lr * (
                (s + 1) / WARM
                if s < WARM
                else 0.5 * (1 + math.cos(math.pi * (s - WARM) / max(1, steps - WARM)))
            )
        o = m(X)
        o = (o if torch.is_tensor(o) else o["ink"]).reshape(BATCH, 1, P, P)
        l = loss(o.float(), torch.cat([L.float(), (~M).float()], 1))
        l.backward()
        torch.nn.utils.clip_grad_norm_(ps, CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (s + 1) % 50 == 0 or s == 0:
            log.append((s + 1, round(l.item(), 4)))
            print(s + 1, log[-1][1], "%.2f s/step" % ((time.time() - t0) / (s + 1)), flush=True)
            assert math.isfinite(l.item())
        if s + 1 in (500, 1000, 2000, steps) and not smoke:
            torch.save(
                {n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad},
                f"{out}_s{s + 1}.pt",
            )
    ch = sum(int((p.detach().cpu() != before[n]).any()) for n, p in m.named_parameters())
    same = all(
        torch.equal(p.detach().cpu(), before[n]) for n, p in m.named_parameters() if not p.requires_grad
    )
    print(
        json.dumps(
            dict(
                arm=arm,
                trainable=sum(p.numel() for p in ps),
                tensors_changed=ch,
                frozen_unchanged=same,
                torch=torch.__version__,
                patches=[len(x[4]) for x in sets],
                mem_GB=round(torch.mps.driver_allocated_memory() / 1e9, 1),
                sec_per_step=round((time.time() - t0) / steps, 3),
            )
        )
    )


if __name__ == "__main__":
    main()
