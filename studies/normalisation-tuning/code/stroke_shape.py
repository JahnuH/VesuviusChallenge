"""Lilian Devarieux's elongation measure, at a threshold that fills 70% of the labelled ink."""

from common import *
from folds import FOLDS
from verdicts import pick
from scipy import ndimage as N
from multiprocessing import Pool


def el(b, amin=30):
    lab, n = N.label(b)
    if not n:
        return np.nan
    a = np.bincount(lab.ravel())[1:]
    r = N.maximum(N.distance_transform_edt(b), lab, range(1, n + 1))
    g = a >= amin
    a, r = a[g].astype(float), np.asarray(r)[g]
    e = a / np.maximum(r, 1) ** 2
    o = np.argsort(e)
    c = np.cumsum(a[o])
    return float(e[o][np.searchsorted(c, c[-1] / 2)])


def w(z):
    f, k = z
    _, ink, sup, _ = load(FOLDS[f][0], k)
    q = sup & ~np.load(f"excl_{f}_{k}.npy")
    near = N.binary_dilation(ink, iterations=12) & q
    o = {"labels": (el(ink & q),) * 2}
    for n, rs in {
        "released": [f"base_{f}"],
        **{
            a: [f"{a}_{f}_lr{pick(a, f)}_s{s}" for s in (42, 43)] for a in ("full", "decoder", "norm", "stem")
        },
        "v5": [f"v5_{f}"],
    }.items():
        x = []
        for r in rs:
            m = np.load(f"runs/{r}_{k}.npy").astype("f4")
            b = m >= np.quantile(m[ink & q], 0.3)
            x.append((el(b & near), el(b & q)))
        o[n] = tuple(np.mean(x, 0))
    return f, k, o


if __name__ == "__main__":
    T = [(f, k) for f in FOLDS for k in FOLDS[f][2]]
    with Pool(5) as p:
        R = p.map(w, T)
    ns = list(R[0][2])
    print("elongation near letters / whole area")
    [print(f, k, " ".join(f"{n} {o[n][0]:.1f}/{o[n][1]:.1f}" for n in ns)) for f, k, o in R]
    print(
        "mean",
        {
            n: (round(np.mean([o[n][0] for _, _, o in R]), 1), round(np.mean([o[n][1] for _, _, o in R]), 1))
            for n in ns
        },
    )
