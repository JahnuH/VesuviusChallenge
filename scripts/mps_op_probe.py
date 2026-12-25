#!/usr/bin/env python3
"""Measure how PyTorch runs the building blocks of a 3D U-Net on Apple GPUs (MPS).

For each op, at tensor sizes a real 3D U-Net uses, this reports whether MPS runs it
natively, falls back to the CPU, errors or crashes. Four independent signals:

1. Strict run. PYTORCH_ENABLE_MPS_FALLBACK is off, so an op with no MPS kernel raises
   NotImplementedError. Only then is it re-run with the fallback on, to time it.
2. CPU use. An op can be registered for MPS and still compute on the CPU inside. Then
   the process burns CPU time while it "runs on the GPU", so CPU seconds per wall
   second is recorded for the MPS run.
3. Wall clock, MPS against CPU, forward and forward+backward.
4. Agreement. MPS output and gradients are compared with the CPU's, because a fast op
   that returns wrong numbers is worse than a slow one.

A control op that is known to fall back is run through the same code, to show that
signals 1 and 2 do fire. Every case runs in its own process, one at a time: a crash
loses one row, and nothing competes for the machine while a case is timed.

Usage: python scripts/mps_op_probe.py [--out docs/MPS_NOTES.md]
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import warnings
from datetime import date
from pathlib import Path

BEGIN = "<!-- mps_op_probe:begin (generated, do not edit) -->"
END = "<!-- mps_op_probe:end -->"

# name -> (label, input shape NCDHW)
CASES = {
    "conv3d": ("conv3d 32→32, k3", (1, 32, 128, 128, 128)),
    "conv3d_deep": ("conv3d 256→256, k3 (deep level)", (1, 256, 32, 32, 32)),
    "conv3d_slab": ("conv3d 32→32, k3 (16-plane slab, batch 2)", (2, 32, 16, 256, 256)),
    "convT3d_k2": ("conv_transpose3d 64→32, k2 s2", (1, 64, 64, 64, 64)),
    "convT3d_k4": ("conv_transpose3d 64→32, k4 s2 p1", (1, 64, 64, 64, 64)),
    "conv3d_grouped": ("grouped conv3d 32→32, k3, groups=8", (1, 32, 128, 128, 128)),
    "conv3d_depthwise": ("depthwise conv3d 32, k3", (1, 32, 128, 128, 128)),
    "conv3d_depthwise7": ("depthwise conv3d 32, k7", (1, 32, 64, 64, 64)),
    "instancenorm3d": ("InstanceNorm3d(32, affine)", (1, 32, 128, 128, 128)),
    "groupnorm5d": ("GroupNorm(8, 32) on 5D", (1, 32, 128, 128, 128)),
}
AUTOCAST = ["conv3d", "convT3d_k2", "conv3d_grouped", "conv3d_depthwise", "instancenorm3d", "groupnorm5d"]
MIN_REPS, MAX_REPS, BUDGET_S = 3, 15, 0.5
# CPU-seconds per second on MPS. Native ops measure 0.00-0.05 and the fallback control about 0.6.
CPU_BUSY = 0.3


def build(name):
    from torch import nn

    return {
        "conv3d": lambda: nn.Conv3d(32, 32, 3, padding=1),
        "conv3d_deep": lambda: nn.Conv3d(256, 256, 3, padding=1),
        "conv3d_slab": lambda: nn.Conv3d(32, 32, 3, padding=1),
        "convT3d_k2": lambda: nn.ConvTranspose3d(64, 32, 2, stride=2),
        "convT3d_k4": lambda: nn.ConvTranspose3d(64, 32, 4, stride=2, padding=1),
        "conv3d_grouped": lambda: nn.Conv3d(32, 32, 3, padding=1, groups=8),
        "conv3d_depthwise": lambda: nn.Conv3d(32, 32, 3, padding=1, groups=32),
        "conv3d_depthwise7": lambda: nn.Conv3d(32, 32, 7, padding=3, groups=32),
        "instancenorm3d": lambda: nn.InstanceNorm3d(32, affine=True),
        "groupnorm5d": lambda: nn.GroupNorm(8, 32),
    }[name]()


def measure(step, sync, reference=False):
    """Median, min, max wall ms and CPU seconds per wall second.

    The CPU reference takes seconds per step, has no kernels to compile and has already run
    one forward pass, so it gets two repeats and no extra warm-up.
    """
    min_reps = 2 if reference else MIN_REPS
    if not reference:
        step()
        sync()
    wall, start, cpu0 = [], time.perf_counter(), time.process_time()
    while len(wall) < min_reps or (len(wall) < MAX_REPS and time.perf_counter() - start < BUDGET_S):
        t = time.perf_counter()
        step()
        sync()
        wall.append((time.perf_counter() - t) * 1e3)
    cpu_ratio = (time.process_time() - cpu0) / (time.perf_counter() - start)
    return {"ms": statistics.median(wall), "min": min(wall), "max": max(wall), "n": len(wall), "cpu": cpu_ratio}


def rel_err(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def run_device(name, device, dtype=None):
    """Time one op on one device. Returns timings and (output, input grad, weight grad)."""
    import torch

    torch.manual_seed(0)
    mod = build(name)
    x = torch.randn(CASES[name][1])
    # Under autocast the input is already half precision, as it is after the first conv of a U-Net.
    mod, x = mod.to(device), x.to(device=device, dtype=dtype).requires_grad_(True)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)

    def forward():
        with torch.autocast(device, dtype=dtype or torch.float16, enabled=dtype is not None):
            return mod(x)

    # A fixed non-uniform cotangent: summing a normalisation layer's output would give a ~zero gradient.
    out = forward()
    torch.manual_seed(1)
    cot = torch.randn(out.shape).to(device=device, dtype=out.dtype)

    def fwd():
        with torch.no_grad():
            forward()

    def fwd_bwd():
        x.grad = None
        mod.zero_grad(set_to_none=True)
        forward().backward(cot)

    result = {"fwd": measure(fwd, sync, device == "cpu"), "train": measure(fwd_bwd, sync, device == "cpu"), "dtype": str(out.dtype).split(".")[-1]}
    return result, (out, x.grad, mod.weight.grad)


def worker(name, mode):
    import torch

    res = {}
    if mode == "op":
        res["mps"], mps_t = run_device(name, "mps")
        mps_t = [t.detach().cpu() for t in mps_t]
        res["cpu"], cpu_t = run_device(name, "cpu")
        res["err"] = [rel_err(a, b) for a, b in zip(mps_t, cpu_t)]
    elif mode == "autocast":
        res["fp32"], ref = run_device(name, "mps")
        for label, dtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
            try:
                res[label], got = run_device(name, "mps", dtype)
                res[label]["err"] = [rel_err(a, b) for a, b in zip(got, ref)]
            except Exception as e:  # recorded in the table, not hidden
                res[label] = {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:140]}"}
    elif mode == "control":
        # Find an op without an MPS kernel in this torch version, rather than assume one.
        m = torch.randn(400, 400)
        candidates = {
            "linalg.eig": torch.linalg.eig,
            "linalg.eigvals": torch.linalg.eigvals,
            "geqrf": torch.geqrf,
            "linalg.ldl_factor": torch.linalg.ldl_factor,
        }
        fn = candidates.get(name)
        if fn is None:
            for key, f in candidates.items():
                try:
                    f(m.to("mps"))
                except NotImplementedError:
                    print("RESULT" + json.dumps({"control": key}))
                    return
                except Exception:
                    continue
            print("RESULT" + json.dumps({"control": None}))
            return
        g = m.to("mps")
        res["mps"] = {"fwd": measure(lambda: fn(g), torch.mps.synchronize)}
        res["cpu"] = {"fwd": measure(lambda: fn(m), lambda: None)}
    print("RESULT" + json.dumps(res))


def spawn(name, mode, fallback=False):
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_ENABLE_MPS_FALLBACK"}
    if fallback:
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    try:
        p = subprocess.run(
            [sys.executable, __file__, "--worker", name, mode], capture_output=True, text=True, env=env, timeout=300
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "detail": "no result in 300 s"}
    warned = [ln.strip() for ln in p.stderr.splitlines() if "fall back" in ln]
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT"):
            return {"status": "ok", "warned": warned, **json.loads(ln[6:])}
    lines = [ln for ln in p.stderr.strip().splitlines() if ln.strip()]
    if p.returncode < 0:
        return {"status": "crash", "detail": f"signal {-p.returncode}: {lines[-1][:160] if lines else ''}"}
    detail = next((ln for ln in reversed(lines) if "Error" in ln), lines[-1] if lines else "")
    return {"status": "unsupported" if "NotImplementedError" in p.stderr else "error", "detail": detail[:200]}


def probe(name, mode="op"):
    r = spawn(name, mode)
    if r["status"] == "unsupported":
        retry = spawn(name, mode, fallback=True)
        retry["strict_error"] = r["detail"]
        return retry
    return r


def verdict(r):
    if r["status"] != "ok":
        return f"**{r['status'].upper()}**: {r['detail']}"
    if "strict_error" in r or r["warned"]:
        return "**CPU fallback** (no MPS kernel)"
    if max(r["mps"][k]["cpu"] for k in ("fwd", "train") if k in r["mps"]) > CPU_BUSY:
        return "**Suspect**: registered, but busy on the CPU"
    if "err" in r and not max(r["err"]) < 1e-3:
        return "**Native, WRONG RESULT**"
    return "Native"


def ms(m):
    return f"{m['ms']:.1f}" if m["ms"] < 100 else f"{m['ms']:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "MPS_NOTES.md")
    args = ap.parse_args()
    if args.worker:
        warnings.simplefilter("always")
        return worker(*args.worker)

    import torch

    if not torch.backends.mps.is_available():
        sys.exit("MPS is not available")
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    t0, load = time.time(), os.getloadavg()[0]

    rows, raw = [], {}
    for name, (label, shape) in CASES.items():
        r = raw[name] = probe(name)
        size = "×".join(map(str, shape))
        if r["status"] == "ok":
            m, c = r["mps"], r["cpu"]
            cells = [
                f"{ms(m['fwd'])} / {ms(c['fwd'])}", f"{c['fwd']['ms'] / m['fwd']['ms']:.1f}×",
                f"{ms(m['train'])} / {ms(c['train'])}", f"{c['train']['ms'] / m['train']['ms']:.1f}×",
                f"{max(m['fwd']['cpu'], m['train']['cpu']):.2f}", f"{max(r['err']):.0e}",
            ]
        else:
            cells = ["–"] * 6
        rows.append(f"| {label} | {size} | {verdict(r)} | " + " | ".join(cells) + " |")
        print(rows[-1], flush=True)

    found = spawn("find", "control").get("control")
    if found:
        c = raw["control"] = probe(found, "control")
        fired = c["status"] == "ok" and "strict_error" in c
        control = (
            f"`{found}` (400×400) raised NotImplementedError in the strict run, and with the fallback on used "
            f"{c['mps']['fwd']['cpu']:.2f} CPU-seconds per second: {ms(c['mps']['fwd'])} ms on MPS, "
            f"{ms(c['cpu']['fwd'])} ms on CPU. Verdict from the same code: {verdict(c)}."
            if fired else f"**The control did not behave as expected:** {c}"
        )
    else:
        control = "**No op without an MPS kernel was found among the candidates, so fallback detection is untested.**"
    print(control, flush=True)

    ac_rows = []
    for name in AUTOCAST:
        r = raw["autocast_" + name] = probe(name, "autocast")
        if r["status"] != "ok" or "strict_error" in r:
            ac_rows.append(f"| {CASES[name][0]} | {verdict(r)} | | | | | | |")
        else:
            base, cells = r["fp32"]["train"]["ms"], [ms(r["fp32"]["train"])]
            for k in ("float16", "bfloat16"):
                a = r[k]
                cells += [a["error"], "–", "–"] if "error" in a else [
                    a["dtype"], f"{ms(a['train'])} ({base / a['train']['ms']:.2f}×)", f"{max(a['err']):.0e}"
                ]
            ac_rows.append(f"| {CASES[name][0]} | " + " | ".join(cells) + " |")
        print(ac_rows[-1], flush=True)

    text = "\n".join([
        BEGIN,
        f"**torch {torch.__version__}**, Python {platform.python_version()}, macOS {platform.mac_ver()[0]}, {chip}, "
        f"{torch.get_num_threads()} CPU threads. Measured {date.today()}; the run took {time.time() - t0:.0f} s, "
        f"load average at start {load:.1f}.",
        "",
        "### Op support, float32",
        "",
        "Times are median ms, MPS / CPU. Speed-up is CPU time over MPS time. CPU use is CPU-seconds per second",
        "during the MPS run: near 0 means the GPU did the work. Error is the largest relative L2 difference from",
        "the CPU result among the output, input gradient and weight gradient.",
        "",
        "| Op | Input (NCDHW) | Verdict | Forward ms | Speed-up | Forward+backward ms | Speed-up | CPU use | Error |",
        "|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        f"**Control for fallback detection.** {control}",
        "",
        "### Autocast on MPS",
        "",
        "Forward+backward ms on MPS (speed-up over float32 on MPS). Inputs are half precision, as inside a U-Net.",
        "The dtype is what the op returned: float32 means autocast cast the input back up to full precision. Error is against float32 on MPS.",
        "",
        "| Op | float32 ms | fp16 dtype | fp16 ms | fp16 error | bf16 dtype | bf16 ms | bf16 error |",
        "|---|---|---|---|---|---|---|---|",
        *ac_rows,
        END,
    ])
    old = args.out.read_text() if args.out.exists() else f"# MPS notes\n\n{BEGIN}{END}\n"
    head, tail = old.split(BEGIN)[0], old.split(END)[1]
    args.out.write_text(head + text + tail)
    raw_path = Path(__file__).resolve().parents[1] / "outputs" / "mps_op_probe.json"
    raw_path.parent.mkdir(exist_ok=True)
    raw_path.write_text(json.dumps(raw, indent=1))


if __name__ == "__main__":
    main()
