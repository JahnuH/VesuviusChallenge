#!/usr/bin/env python3
"""Compare gradients of villa's MPS convolution replacement with torch's.

villa's speed_up_3d_convs swaps nn.Conv3d / nn.ConvTranspose3d for versions built from
2D kernels. For every convolution in mps_op_probe.py this compares output, input, weight
and bias gradients on MPS, for villa's version and for torch's own, against a float64
CPU reference. A small U-Net then checks that errors do not build up over layers and
optimiser steps.

Usage: python scripts/mps_grad_parity.py VILLA_CHECKOUT
"""

import copy
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from mps_op_probe import CASES, build  # noqa: E402

path = Path(sys.argv[1]) / "vesuvius/src/vesuvius/models/utilities/mps_conv3d.py"
spec = importlib.util.spec_from_file_location("mps_conv3d", path)
villa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(villa)


def rel(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def grads(mod, x, cot, device, dtype=torch.float32, amp=None):
    mod = copy.deepcopy(mod).to(device=device, dtype=dtype)
    x = x.to(device=device, dtype=dtype).requires_grad_(True)
    with torch.autocast("mps", dtype=amp or torch.float16, enabled=amp is not None):
        out = mod(x)
    out.backward(cot.to(device=device, dtype=out.dtype))
    return [t.detach().cpu() for t in (out, x.grad, mod.weight.grad, mod.bias.grad)]


def swap(mod):
    """villa's version of a single module, or None when villa leaves it alone."""
    box = nn.Sequential(copy.deepcopy(mod))
    return box[0] if villa.speed_up_3d_convs(box) else None


def fmt(errs):
    return " | ".join(f"{e:.0e}" for e in errs)


print(f"torch {torch.__version__}, villa file {path}\n")
print("Relative L2 error against float64 on CPU\n")
print("| Op | Version | Output | Input grad | Weight grad | Bias grad |\n|---|---|---|---|---|---|")
worst = 0.0
for name in (n for n in CASES if n.startswith("conv")):
    label, shape = CASES[name]
    torch.manual_seed(0)
    mod, x = build(name), torch.randn(shape)
    with torch.no_grad():
        cot = torch.randn(mod.to("mps")(x.to("mps")).shape)
    mod = mod.cpu()
    ref = grads(mod, x, cot, "cpu", torch.float64)
    print(f"| {label} | torch | {fmt(map(rel, grads(mod, x, cot, 'mps'), ref))} |", flush=True)
    fast = swap(mod)
    if fast is None:
        print(f"| {label} | villa | not replaced by villa | | | |")
        continue
    errs = list(map(rel, grads(fast, x, cot, "mps"), ref))
    worst = max(worst, *errs)
    print(f"| {label} | villa | {fmt(errs)} |", flush=True)
    for amp in (torch.float16, torch.bfloat16):
        for who, m in (("torch", mod), ("villa", fast)):
            errs = map(rel, grads(m, x, cot, "mps", amp=amp), ref)
            print(f"| {label} | {who}, {str(amp)[6:]} autocast | {fmt(errs)} |", flush=True)
print(f"\nWorst float32 error for villa: {worst:.1e}\n")


class UNet(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        block = lambda i, o, s=1: nn.Sequential(  # noqa: E731
            nn.Conv3d(i, o, 3, stride=s, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01),
            nn.Conv3d(o, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01))
        self.e1, self.e2, self.e3 = block(1, w), block(w, 2 * w, 2), block(2 * w, 4 * w, 2)
        self.u2, self.d2 = nn.ConvTranspose3d(4 * w, 2 * w, 2, stride=2), block(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose3d(2 * w, w, 2, stride=2), block(2 * w, w)
        self.head = nn.Conv3d(w, 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(a)
        y = self.d2(torch.cat([self.u2(self.e3(b)), b], 1))
        return self.head(self.d1(torch.cat([self.u1(y), a], 1)))


torch.manual_seed(0)
base, x = UNet(), torch.randn(1, 1, 64, 64, 64)
y = (torch.nn.functional.avg_pool3d(x, 5, 1, 2) > 0).float()
loss_fn = nn.functional.binary_cross_entropy_with_logits
nets = {"cpu float64": base.double(), "torch mps": None, "villa mps": None}
nets["torch mps"] = copy.deepcopy(base).float().to("mps")
nets["villa mps"] = copy.deepcopy(base).float().to("mps")
print(f"U-Net, 64³ input: villa replaced {villa.speed_up_3d_convs(nets['villa mps'])} layers")
curves, first = {}, {}
for k, net in nets.items():
    p = next(net.parameters())
    xi, yi, opt = x.to(p), y.to(p), torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)
    curves[k] = []
    for step in range(12):
        opt.zero_grad()
        loss = loss_fn(net(xi), yi)
        loss.backward()
        if step == 0:
            first[k] = {n: q.grad.detach().cpu().double() for n, q in net.named_parameters()}
        opt.step()
        curves[k].append(float(loss.detach()))
ref = first["cpu float64"]
for k in ("torch mps", "villa mps"):
    errs = {n: rel(first[k][n], ref[n]) for n in ref if ref[n].norm() > 1e-10}
    total = rel(torch.cat([v.flatten() for v in first[k].values()]), torch.cat([v.flatten() for v in ref.values()]))
    name = max(errs, key=errs.get)
    print(f"  {k}: whole gradient error {total:.1e}; worst single parameter {name} {errs[name]:.1e}")
for k, c in curves.items():
    print(f"  {k:12s} loss " + " ".join(f"{v:.5f}" for v in c))
