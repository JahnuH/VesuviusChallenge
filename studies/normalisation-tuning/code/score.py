"""score.py FOLD DELTA.pt|none OUT.json : AUC and false ink on the scored sheets, AUC on the kept-back blocks of the training sheets."""

import sys, json, torch
from common import *
from folds import FOLDS
from train import inner

f, d, out = sys.argv[1:4]
sc, tr, te = FOLDS[f]
c, m, I = model(CKPT, "cpu")
if d != "none":
    sd = torch.load(d, weights_only=True)
    P = dict(m.named_parameters())
    assert set(sd) <= set(P)
    with torch.no_grad():
        [P[n].copy_(v) for n, v in sd.items()]
m = m.to("mps").eval()
r = {}


def go(k):
    v, ink, sup, _ = load(sc, k)
    v = v[::-1] if sc == "1447" else v
    return run(c, m, I, v[2:19], sup), ink, sup


def fpr80(s, l):
    return float((s[~l] >= np.quantile(s[l], 0.2)).mean())


for k in te:
    p, ink, sup = go(k)
    q = sup & ~np.load(f"excl_{f}_{k}.npy")
    r[k] = dict(auc=float(auc(p[q], ink[q])), fpr80=fpr80(p[q], ink[q]), auc_all=float(auc(p[sup], ink[sup])))
    np.save(out.replace(".json", f"_{k}.npy"), p.astype("f2"))
iv = []
for k in tr:
    p, ink, sup = go(k)
    va = inner(sup)
    iv.append(float(auc(p[va], ink[va])))
r["inner"] = float(np.mean(iv))
json.dump(r, open(out, "w"))
print(
    f, d, {k: (round(v["auc"], 4) if isinstance(v, dict) else round(v, 4)) for k, v in r.items()}, flush=True
)
