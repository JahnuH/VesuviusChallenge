"""Downloads the two labelled PHerc1447 surfaces and checks every file against its published SHA-256."""

import os, hashlib, urllib.request, time
from concurrent.futures import ThreadPoolExecutor


def get(u, t=5):
    for k in range(t):
        try:
            return urllib.request.urlopen(u, timeout=40).read()
        except Exception:
            if k == t - 1:
                raise
            time.sleep(2 * (k + 1))


def f1447():
    H = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main/"
    sums = dict(
        reversed(l.split(maxsplit=1)) for l in get(H + "SHA256SUMS").decode().splitlines() if l.strip()
    )
    sums = {k.strip().lstrip("*./"): v for k, v in sums.items()}
    fs = (
        [f"{w}/layers/{i:02d}.tif" for w in ("w058", "w060") for i in range(24)]
        + [f"{w}/tifxyz/{a}.tif" for w in ("w058", "w060") for a in "xyz"]
        + [f"{w}/labels/{n}.png" for w in ("w058", "w060") for n in ("inklabels", "mask")]
    )

    def one(f):
        p = "data/1447/" + f.replace("tifxyz/", "")
        if not os.path.exists(p):
            b = get(H + f)
            assert hashlib.sha256(b).hexdigest() == sums[f], f
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p + ".t", "wb").write(b)
            os.replace(p + ".t", p)

    with ThreadPoolExecutor(6) as q:
        list(q.map(one, fs))
    print("1447 ok", len(fs), "files, checksums match", flush=True)


f1447()
