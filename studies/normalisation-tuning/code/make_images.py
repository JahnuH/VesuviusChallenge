"""Side-by-side images. Shows the window with the most labelled ink and greys out everything without a published label."""

from common import *
from folds import FOLDS
from verdicts import pick
from PIL import ImageDraw
from scipy.ndimage import uniform_filter
import os

os.makedirs("images", exist_ok=True)
for f in FOLDS:
    for k in FOLDS[f][2]:
        v, ink, sup, _ = load(FOLDS[f][0], k)
        W = 900
        H = 700
        d = uniform_filter(ink.astype("f4"), (H, W), mode="constant")
        d[: H // 2] = 0
        d[-H // 2 :] = 0
        d[:, : W // 2] = 0
        d[:, -W // 2 :] = 0
        y, x = np.unravel_index(d.argmax(), d.shape)
        s = np.s_[y - H // 2 : y + H // 2, x - W // 2 : x + W // 2]
        T = []
        T.append(("scan, middle layer", np.where(sup[s], v[10][s], 150).astype("u1")))
        T.append(("label (grey: not labelled)", np.where(sup[s], np.where(ink[s], 0, 255), 150).astype("u1")))
        for n, r in (
            ("released ink_9um", f"base_{f}"),
            ("full retraining", f"full_{f}_lr{pick('full', f)}_s42"),
            ("normalisation only", f"norm_{f}_lr{pick('norm', f)}_s42"),
            ("Reader V5, untouched", f"v5_{f}"),
        ):
            m = np.load(f"runs/{r}_{k}.npy").astype("f4")
            lo, hi = np.percentile(m[sup], [40, 99.5])
            T.append(
                (n, np.where(sup[s], 255 - 255 * np.clip((m[s] - lo) / (hi - lo), 0, 1), 150).astype("u1"))
            )  # nothing outside the published labels is shown
        C = Image.new("L", (3 * W + 40, 2 * (H + 44)), 255)
        D = ImageDraw.Draw(C)
        for i, (n, a) in enumerate(T):
            X, Y = (i % 3) * (W + 20), (i // 3) * (H + 44)
            D.text((X + 8, Y + 6), f"{k}: {n}", fill=0, font_size=28)
            C.paste(Image.fromarray(a), (X, Y + 42))
        C.resize((C.width * 2 // 3, C.height * 2 // 3)).save(f"images/{f}_{k}.png")
