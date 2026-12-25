# MPS notes

<!-- mps_op_probe:begin (generated, do not edit) -->
**torch 2.16.0**, Python 3.14.11, macOS 27.3, Apple M5 Max, 6 CPU threads. Measured 2026-12-25; the run took 138 s, load average at start 1.8.

### Op support, float32

Times are median ms, MPS / CPU. Speed-up is CPU time over MPS time. CPU use is CPU-seconds per second
during the MPS run: near 0 means the GPU did the work. Error is the largest relative L2 difference from
the CPU result among the output, input gradient and weight gradient.

| Op | Input (NCDHW) | Verdict | Forward ms | Speed-up | Forward+backward ms | Speed-up | CPU use | Error |
|---|---|---|---|---|---|---|---|---|
| conv3d 32→32, k3 | 1×32×128×128×128 | Native | 8.8 / 691 | 78.6× | 193 / 2138 | 11.1× | 0.01 | 7e-07 |
| conv3d 256→256, k3 (deep level) | 1×256×32×32×32 | Native | 7.8 / 131 | 16.8× | 63.1 / 329 | 5.2× | 0.02 | 2e-06 |
| conv3d 32→32, k3 (16-plane slab, batch 2) | 2×32×16×256×256 | Native | 8.5 / 683 | 80.1× | 195 / 2107 | 10.8× | 0.02 | 7e-07 |
| conv_transpose3d 64→32, k2 s2 | 1×64×64×64×64 | Native | 16.1 / 42.3 | 2.6× | 45.3 / 114 | 2.5× | 0.01 | 0e+00 |
| conv_transpose3d 64→32, k4 s2 p1 | 1×64×64×64×64 | Native | 148 / 325 | 2.2× | 246 / 906 | 3.7× | 0.00 | 1e-06 |
| grouped conv3d 32→32, k3, groups=8 | 1×32×128×128×128 | Native | 268 / 281 | 1.0× | 591 / 1047 | 1.8× | 0.00 | 2e-07 |
| depthwise conv3d 32, k3 | 1×32×128×128×128 | Native | 350 / 755 | 2.2× | 1393 / 1722 | 1.2× | 0.00 | 3e-05 |
| depthwise conv3d 32, k7 | 1×32×64×64×64 | Native | 404 / 1122 | 2.8× | 1958 / 3916 | 2.0× | 0.00 | 9e-06 |
| InstanceNorm3d(32, affine) | 1×32×128×128×128 | Native | 1.7 / 16.5 | 9.6× | 4.2 / 23.2 | 5.5× | 0.07 | 1e-05 |
| GroupNorm(8, 32) on 5D | 1×32×128×128×128 | Native | 2.9 / 3.5 | 1.2× | 7.6 / 10.2 | 1.3× | 0.04 | 1e-05 |

**Control for fallback detection.** `linalg.ldl_factor` (400×400) raised NotImplementedError in the strict run, and with the fallback on used 0.60 CPU-seconds per second: 1.9 ms on MPS, 0.5 ms on CPU. Verdict from the same code: **CPU fallback** (no MPS kernel).

### Autocast on MPS

Forward+backward ms on MPS (speed-up over float32 on MPS). Inputs are half precision, as inside a U-Net.
The dtype is what the op returned: float32 means autocast cast the input back up to full precision. Error is against float32 on MPS.

| Op | float32 ms | fp16 dtype | fp16 ms | fp16 error | bf16 dtype | bf16 ms | bf16 error |
|---|---|---|---|---|---|---|---|
| conv3d 32→32, k3 | 193 | float16 | 210 (0.92×) | 4e-04 | bfloat16 | 174 (1.11×) | 3e-03 |
| conv_transpose3d 64→32, k2 s2 | 45.3 | float32 | 45.7 (0.99×) | 2e-04 | float32 | 45.6 (0.99×) | 2e-03 |
| grouped conv3d 32→32, k3, groups=8 | 591 | float16 | 364 (1.62×) | 4e-04 | bfloat16 | 360 (1.64×) | 3e-03 |
| depthwise conv3d 32, k3 | 1392 | float16 | 1203 (1.16×) | 4e-04 | bfloat16 | 1134 (1.23×) | 3e-03 |
| InstanceNorm3d(32, affine) | 4.2 | float32 | 5.7 (0.75×) | 2e-04 | float32 | 5.7 (0.74×) | 2e-03 |
| GroupNorm(8, 32) on 5D | 7.6 | float32 | 9.1 (0.83×) | 2e-04 | float32 | 9.1 (0.84×) | 2e-03 |
<!-- mps_op_probe:end -->

## What this means for architecture

All the ops probed run natively, but torch's own 3D convolutions are slow to
train. villa ships a replacement, `speed_up_3d_convs_on_mps(model, device)` in
`vesuvius/models/utilities/mps_conv3d.py`, that computes them from 2D kernels.
Measured on torch 2.16.0, float32, median ms, output difference at most 2e-06:

| Op | Forward: torch | Forward: villa | Forward+backward: torch | Forward+backward: villa |
|---|---|---|---|---|
| conv3d 32→32, k3, 128³ | 8.8 | 13.7 | 193.8 | 62.7 |
| conv3d 256→256, k3, 32³ | 7.8 | 6.2 | 63.9 | 22.0 |
| depthwise conv3d 32, k3, 128³ | 352.3 | 12.6 | 1390.2 | 58.4 |
| conv_transpose3d 64→32, k2 s2, 64³ | 16.2 | 4.8 | 45.3 | 9.8 |

- **Use villa's replacement for training.** It is 3-5x faster for ordinary and
  transposed convolutions and 24x faster for depthwise.
- **For inference, large shallow conv3d layers are faster in plain torch** (8.8
  against 13.7 ms), so the replacement is not a win everywhere.
- **Depthwise convolutions are usable only with the replacement.**
- It covers transposed convolutions only when kernel equals stride, so prefer
  k2 s2 upsampling to k4 s2.
- Autocast returns float32 from transposed convolutions and norms.

Gradients match too, see below. Single ops were timed, not a whole U-Net.
Memory headroom has not been measured.

## Gradient parity of villa's replacement

**No divergence found.** Measured 2026-12-26 on torch 2.16.0, macOS 27.3, villa
`54e1f07ad`, with `scripts/mps_grad_parity.py`. Each cell is the relative L2
error against a float64 CPU reference, torch's MPS version / villa's version,
float32.

| Op | Output | Input grad | Weight grad | Bias grad |
|---|---|---|---|---|
| conv3d 32→32, k3, 128³ | 5e-07 / 2e-07 | 5e-07 / 2e-07 | 3e-05 / 2e-06 | 2e-07 / 2e-07 |
| conv3d 256→256, k3, 32³ | 1e-06 / 5e-07 | 1e-06 / 5e-07 | 3e-06 / 1e-06 | 1e-07 / 1e-07 |
| conv3d 32→32, k3, 16-plane slab | 5e-07 / 2e-07 | 5e-07 / 2e-07 | 3e-05 / 2e-06 | 4e-07 / 4e-07 |
| conv_transpose3d 64→32, k2 s2 | 1e-07 / 1e-07 | 3e-07 / 3e-07 | 9e-06 / 6e-07 | 2e-07 / 2e-07 |
| conv_transpose3d 64→32, k4 s2 p1 | 4e-07 / not replaced | 8e-07 / – | 9e-06 / – | 2e-07 / – |
| grouped conv3d 32→32, k3, groups=8 | 2e-07 / 1e-07 | 2e-07 / 1e-07 | 3e-05 / 2e-06 | 2e-07 / 2e-07 |
| depthwise conv3d 32, k3 | 1e-07 / 7e-08 | 9e-08 / 7e-08 | 3e-05 / 4e-07 | 2e-07 / 2e-07 |
| depthwise conv3d 32, k7, 64³ | 3e-07 / 1e-07 | 3e-07 / 1e-07 | 9e-06 / 4e-07 | 1e-07 / 1e-07 |

- **villa's gradients are as close to the reference as torch's, or closer.** The
  worst float32 error is 1.6e-06.
- **A small U-Net trains identically.** With 13 layers replaced, on a 64³ input,
  12 SGD steps gave the same losses to five decimals as float64 on the CPU and
  as torch's own MPS convolutions.
- **Autocast differs in one place.** torch keeps transposed convolutions in
  float32, and villa's version runs them in half precision. Its error there rises
  from about 1e-07 to 4e-04 (fp16) or 3e-03 (bf16), the same as every other
  convolution under autocast.
- Not covered: long runs, strided single ops, dilation, and other torch versions.
  Rerun the script after changing torch or macOS.

## reader-v3 on this Mac

Measured 2026-12-26: torch 2.16.0, macOS 27.3, villa `54e1f07ad`. Median of six runs
on four 17×384×384 tiles of real CT (PHerc0841 w00, 9.366 µm). Network time only.
reader-v3 has 3 Conv3d and 63 Conv2d layers. Errors are in ink probability (0 to 1),
against float32 on the CPU.

| Device | Convolutions | Precision | ms per tile | Largest error |
|---|---|---|---|---|
| CPU | torch | float32 | 620 | – |
| MPS | torch | float32 (what villa's `infer.py` runs) | 27.6 | < 0.00001 |
| MPS | torch | fp16 | **18.1** | 0.0008 |
| MPS | torch | bf16 | 18.4 | 0.0077 |
| MPS | villa | float32 | 26.6 | < 0.00001 |
| MPS | villa | fp16 | 23.2 | 0.0008 |
| MPS | villa | bf16 | 26.2 | 0.0098 |

`infer.py` only uses half precision on CUDA. A full segment has not been timed.

## Fine-tuning ink_9um on this Mac

Measured 2026-12-26: torch 2.16.0, villa `54e1f07ad`, `hybrid_3d2d-seed43` step 75000,
batch 64 of 17×128×128, SGD. Random input and labels: this times the step only, and
nothing was learned from scroll data. Median of seven steps, forward, backward and update.

| Convolutions | Precision | s per step | 2,500 steps | GPU memory |
|---|---|---|---|---|
| torch | float32 | 4.57 | 191 min | 18 GB |
| torch | bf16 | 4.23 | 176 min | 20 GB |
| villa | float32 | 1.45 | 60 min | 26 GB |
| villa | bf16 | **1.29** | **54 min** | 27 GB |

**Use villa's convolutions for training and torch's for reader-v3 inference.** Data
loading is not included.
