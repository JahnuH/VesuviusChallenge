"""Downloads the labelled part of one PHerc0841 sheet. usage: fetch_pherc0841.py w00|ag144|ag174"""

import sys, json, time, urllib.request, urllib.error, os, numpy as np
from concurrent.futures import ThreadPoolExecutor

B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/"
S = {
    "w00": "20260220213127-w00",
    "ag144": "20260220214732-auto_grown_20260220144552896",
    "ag174": "20260221022814-auto_grown_20260220174252405",
}


def get(u):
    for k in range(6):
        try:
            return urllib.request.urlopen(u, timeout=20).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            pass
        time.sleep(1 + k)
    raise RuntimeError(u)


k = sys.argv[1]
s = S[k]
os.makedirs("data/0841", exist_ok=True)
from vc_reader.reader import open_zarr

for n in ("inklabels", "supervision"):
    p = f"data/0841/{k}_{n}_l2.npy"
    if not os.path.exists(p):
        np.save(
            p,
            np.squeeze(
                np.asarray(
                    open_zarr(f"{B}{s}/ink-labels/2.403um-volume-20260319124803/20260918/{n}.zarr", level=2)[
                        :
                    ]
                )
            ),
        )
b = f"{B}{s}/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/0"
d = json.loads(get(b + "/.zarray"))
Z, H, W = d["shape"]
sup = np.load(f"data/0841/{k}_supervision_l2.npy") > 0
y, x = np.nonzero(sup)
r = lambda q, n, m: (max(int(q.min() * n / m) - 200, 0) // 128, min(int(q.max() * n / m) + 200, n - 1) // 128)
(y0, y1), (x0, x1) = r(y, H, sup.shape[0]), r(x, W, sup.shape[1])
C = [(i, j) for i in range(y0, y1 + 1) for j in range(x0, x1 + 1)]
o = np.zeros((Z, H, W), "u1")
t = time.time()


def one(c):
    q = get(f"{b}/0/{c[0]}/{c[1]}")
    if q is None:
        return 1
    a = o[:, c[0] * 128 : c[0] * 128 + 128, c[1] * 128 : c[1] * 128 + 128]
    a[:] = np.frombuffer(q, "u1").reshape(d["chunks"])[:, : a.shape[1], : a.shape[2]]
    return 0


with ThreadPoolExecutor(16) as e:
    miss = sum(e.map(one, C))
np.save(f"data/0841/{k}_sv.tmp.npy", o)
os.replace(f"data/0841/{k}_sv.tmp.npy", f"data/0841/{k}_sv.npy")
print(k, "chunks", len(C), "absent", miss, "%.0fs" % (time.time() - t))
