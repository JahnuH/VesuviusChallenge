"""Marks scored pixels that lie within 24 voxels (3D) of a training label in the same fold."""

import os, urllib.request, numpy as np, tifffile
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from common import *
from folds import FOLDS

seg = {
    "w00": "20260220213127-w00",
    "ag144": "20260220214732-auto_grown_20260220144552896",
    "ag174": "20260221022814-auto_grown_20260220174252405",
}


def mesh(sc, k):
    if sc == "1447":
        return np.stack([tifffile.imread(f"data/1447/{k}/{a}.tif") for a in "xyz"], -1).astype("f4")
    s = seg[k]
    b = f"https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0841/segments/{s}/mesh/{s.split('-')[0]}-on-20250821151531-9.366um.tifxyz/"
    o = []
    for a in "xyz":
        p = f"data/0841/{k}_{a}.tif"
        if not os.path.exists(p):
            urllib.request.urlretrieve(b + a + ".tif", p)
        o.append(tifffile.imread(p))
    print(k, urllib.request.urlopen(b + "meta.json").read()[:300])
    return np.stack(o, -1).astype("f4")


Q = {}
for sc in SHEETS:
    for k in SHEETS[sc]:
        v, ink, sup, (oy, ox) = load(sc, k)
        g = mesh(sc, k)
        full = (
            np.load(f"data/0841/{k}_sv.npy", mmap_mode="r").shape[1:]
            if sc == "0841"
            else Image.open(f"data/1447/{k}/labels/mask.png").size[::-1]
        )
        fy, fx = full[0] / g.shape[0], full[1] / g.shape[1]
        yy, xx = np.nonzero(sup[::4, ::4])
        bad = g[..., 2] <= 0
        g[bad] = np.nan
        c = [(yy * 4 + oy) / fy, (xx * 4 + ox) / fx]
        pt = np.stack([map_coordinates(g[..., i], c, order=1, mode="nearest") for i in range(3)], -1)
        ok = np.isfinite(pt).all(1)
        Q[k] = (pt, ok, yy, xx, sup.shape)
        print(
            k,
            "mesh",
            g.shape[:2],
            "px per vertex %.2f %.2f" % (fy, fx),
            "points",
            len(pt),
            "valid %.3f" % ok.mean(),
            flush=True,
        )
for f, (sc, tr, te) in FOLDS.items():
    T = cKDTree(np.concatenate([Q[k][0][Q[k][1]] for k in tr]))
    for k in te:
        pt, ok, yy, xx, sh = Q[k]
        d = np.full(len(pt), np.inf)
        d[ok] = T.query(pt[ok])[0]
        m = np.zeros((-(-sh[0] // 4), -(-sh[1] // 4)), bool)
        m[yy, xx] = d < 24
        m = np.kron(m, np.ones((4, 4), bool))[: sh[0], : sh[1]]
        np.save(f"excl_{f}_{k}.npy", m)
        print(
            "fold",
            f,
            k,
            "nearest %.0f voxels" % d.min(),
            "dropped %.1f%%" % (100 * (d < 24).mean()),
            flush=True,
        )
