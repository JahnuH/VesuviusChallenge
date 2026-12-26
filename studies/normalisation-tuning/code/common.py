"""Shared parts: loading a labelled sheet, loading ink_9um, tiled reading and AUC.

Set two environment variables first: VILLA (a clone of ScrollPrize/villa) and INK9UM (the ink_9um seed 42 checkpoint)."""

import sys, io, contextlib, os, numpy as np, torch
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, os.environ["VILLA"] + "/vesuvius/src")  # a clone of ScrollPrize/villa
CKPT = os.environ["INK9UM"]  # ink_9um hybrid_3d2d-seed42 step-075000.pth
HERE = os.getcwd() + "/"  # data/ and runs/ live in the folder you run from
SHEETS = {"0841": ["w00", "ag144", "ag174"], "1447": ["w058", "w060"]}


def load(scroll, k, pad=192):
    """21 centred layers (u8), ink, supervision on the scan grid, cropped to the labelled box."""
    if scroll == "0841":
        sv = np.load(HERE + f"data/0841/{k}_sv.npy", mmap_mode="r")
        H, W = sv.shape[1:]

        def g(n):
            a = np.load(HERE + f"data/0841/{k}_{n}_l2.npy") > 0
            y = np.minimum((np.arange(H) + 0.5) * a.shape[0] / H, a.shape[0] - 1).astype(int)
            x = np.minimum((np.arange(W) + 0.5) * a.shape[1] / W, a.shape[1] - 1).astype(int)
            return a[y][:, x]

        ink, sup = g("inklabels"), g("supervision")
        z0 = 3
    else:
        p = HERE + f"data/1447/{k}/"
        im = lambda n: np.asarray(Image.open(p + f"labels/{n}.png").convert("L"))
        ink, sup = im("inklabels") > 127, im("mask") > 0
        z0 = 1
    ys, xs = np.nonzero(sup)
    y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
    if scroll == "0841":
        v = np.array(sv[z0 : z0 + 21, y0:y1, x0:x1])
    else:
        import tifffile

        v = np.stack([tifffile.imread(p + f"layers/{i:02d}.tif")[y0:y1, x0:x1] for i in range(z0, z0 + 21)])
    ink, sup = ink[y0:y1, x0:x1], sup[y0:y1, x0:x1]
    sup = sup & (v[10] > 0)
    return v, ink & sup, sup, (int(y0), int(x0))


def model(p, dev="mps"):
    from vesuvius.ink_detection.inference import infer as I

    with contextlib.redirect_stdout(io.StringIO()):
        c = I.configure_model(I.parse_args(["x", p, "x.tif", "--device", "cpu", "--no-compile"]))
    return c, c.model.eval().to(dev), I


def run(c, m, I, v, sup, B=64, dev="mps"):
    P = c.patch_size
    T = P // 2
    H, W = v.shape[1:]
    h = np.hanning(P + 2)[1:-1]
    w = np.outer(h, h).astype("f4")
    A = np.zeros((H, W), "f4")
    Z = np.zeros_like(A)
    t = [
        (y, x)
        for y in sorted({*range(0, H - P, T), H - P})
        for x in sorted({*range(0, W - P, T), W - P})
        if sup[y : y + P, x : x + P].any()
    ]
    with torch.inference_mode():
        for k in range(0, len(t), B):
            X = torch.stack(
                [
                    torch.as_tensor(
                        np.asarray(I.normalize_flat_patch(v[:, y : y + P, x : x + P].copy(), c.preprocessing))
                    )
                    .float()
                    .reshape(1, 17, P, P)
                    for y, x in t[k : k + B]
                ]
            ).to(dev)
            r = m(X)
            r = torch.sigmoid((r if torch.is_tensor(r) else r["ink"]).float()).cpu().numpy().reshape(-1, P, P)
            for (y, x), q in zip(t[k : k + B], r):
                A[y : y + P, x : x + P] += q * w
                Z[y : y + P, x : x + P] += w
    return A / Z.clip(1e-6)


def auc(s, l):
    l = np.asarray(l, bool)
    n = l.sum()
    return (rankdata(s)[l].sum() - n * (n + 1) / 2) / (n * (~l).sum())
