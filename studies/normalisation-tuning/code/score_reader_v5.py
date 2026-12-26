"""Scores Reader V5, untouched, on the same pixels. usage: score_reader_v5.py ABCD

Set READER_V5 (a clone of DomRusso2/reader-v5) and READER_V5_CKPT (reader-v5.pt)."""

import sys, os, time, torch

sys.path.insert(0, os.environ["READER_V5"] + "/src")
from common import *
from folds import FOLDS
from reader_v5.network import load_reader
from reader_v5.infer import read_slab, find_direction

m = load_reader(os.environ["READER_V5_CKPT"], "mps")
f1 = None
for f in sys.argv[1]:
    sc, _, te = FOLDS[f]
    for k in te:
        v, ink, sup, _ = load(sc, k)
        v = (v[::-1] if sc == "1447" else v).copy()
        if f in "AC":
            c = [np.argwhere(sup).mean(0).astype(int)]
            y, x = c[0]
            q = v[:, y : y + 384, x : x + 384]
            g = read_slab(m, q, device="mps")[0]
            m.to("cpu")
            h = read_slab(m, q, device="cpu")[0]
            m.to("mps")
            print("MPS against CPU, largest difference %.5f" % np.abs(g - h).max(), flush=True)
        d = find_direction(m, v, device="mps")
        t = time.time()
        p, _ = read_slab(m, v, device="mps", batch_size=4)
        torch.mps.synchronize()
        q = sup & ~np.load(f"excl_{f}_{k}.npy")
        np.save(f"runs/v5_{f}_{k}.npy", p.astype("f2"))
        print(
            f,
            k,
            "AUC %.4f" % auc(p[q], ink[q]),
            "false ink %.3f" % (p[q][~ink[q]] >= np.quantile(p[q][ink[q]], 0.2)).mean(),
            "V5 would flip the order we used:",
            bool(d[0]),
            "%.2f %.2f" % d[1:],
            "%.0fs" % (time.time() - t),
            flush=True,
        )
