"""Applies the rules in PLAN.md. The same resampled 128 px blocks are used for every version."""

import json
from common import *
from folds import FOLDS
from multiprocessing import Pool

ARMS = ("full", "decoder", "norm", "stem")
LR = ("0.002", "0.02")
SD = (42, 43)
J = lambda n: json.load(open(f"runs/{n}.json"))
pick = lambda a, f: max(LR, key=lambda l: np.mean([J(f"{a}_{f}_lr{l}_s{s}")["inner"] for s in SD]))


def fpr(s, l):
    return (s[~l] >= np.quantile(s[l], 0.2)).mean()


def work(z):
    f, k = z
    sc, _, te = FOLDS[f]
    _, ink, sup, _ = load(sc, k)
    q = sup & ~np.load(f"excl_{f}_{k}.npy")
    yy, xx = np.nonzero(q)
    b = (yy // 128) * 1000 + xx // 128
    U, inv = np.unique(b, return_inverse=True)
    ix = [np.nonzero(inv == i)[0][::12] for i in range(len(U))]
    l = ink[q]
    N = {"released": [f"base_{f}"]}
    for a in ARMS:
        N[a] = [f"{a}_{f}_lr{pick(a, f)}_s{s}" for s in SD]
        N[a + "@0.002"] = [f"{a}_{f}_lr0.002_s{s}" for s in SD]
    M = {n: [np.load(f"runs/{r}_{k}.npy")[q].astype("f4") for r in rs] for n, rs in N.items()}
    rng = np.random.default_rng(7 if f in "AC" else 8)
    D = [np.concatenate([ix[i] for i in rng.integers(0, len(U), len(U))]) for _ in range(400)]
    return (
        f,
        k,
        {
            n: (
                np.mean([auc(m, l) for m in ms]),
                np.array([np.mean([auc(m[i], l[i]) for m in ms]) for i in D]),
                np.mean([fpr(m, l) for m in ms]),
            )
            for n, ms in M.items()
        },
    )


if __name__ == "__main__":
    T = [(f, k) for f in FOLDS for k in FOLDS[f][2]]
    with Pool(5) as p:
        R = {(f, k): r for f, k, r in p.map(work, T)}

    def agg(n, i):
        return np.mean([np.mean([R[f, k][n][i] for k in FOLDS[f][2]], 0) for f in FOLDS], 0)

    print("rates", {a: {f: pick(a, f) for f in FOLDS} for a in ARMS})
    out = {}
    for sfx in ("", "@0.002"):
        print("--- rate chosen by the rule" if not sfx else "--- 0.002 everywhere (not the planned analysis)")
        for a in ARMS:
            n = a + sfx
            g = agg(n, 1) - agg("released", 1)
            d = agg(n, 1) - agg("full" + sfx, 1)
            G, Dm = agg(n, 0) - agg("released", 0), agg(n, 0) - agg("full" + sfx, 0)
            lo, hi = np.percentile(d, [2.5, 97.5])
            v = "" if a == "full" else ("AS GOOD" if lo > -0.03 else "WORSE" if hi < 0 else "UNDECIDED")
            if a != "full" and lo > -0.03 and hi < 0:
                v = "AS GOOD and also below full"
            print(
                f"{a:8} gain {G:+.3f} [{np.percentile(g, 2.5):+.3f},{np.percentile(g, 97.5):+.3f}]  vs full {Dm:+.3f} [{lo:+.3f},{hi:+.3f}] {v}  false ink {agg(n, 2):.3f} (released {agg('released', 2):.3f})"
            )
            out[n] = dict(gain=float(G), vs_full=float(Dm), lo=float(lo), hi=float(hi), verdict=v)
    for sc, fs in (("1447", "AB"), ("0841", "CD")):
        print(
            sc,
            {
                a: round(
                    float(
                        np.mean(
                            [
                                np.mean([R[f, k][a][0] - R[f, k]["released"][0] for k in FOLDS[f][2]])
                                for f in fs
                            ]
                        )
                    ),
                    3,
                )
                for a in ARMS
            },
        )
    json.dump(out, open("verdicts.json", "w"), indent=1)
