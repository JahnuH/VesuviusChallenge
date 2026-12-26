"""Turns a tuned part into a normal ink_9um checkpoint that villa's own inference can load.
usage: export_checkpoint.py TUNED.pt OUT.pth

villa's checkpoints hold many tensors twice under different names, so the values are written through the model itself."""

import sys, torch
from common import model, CKPT

_, m, _ = model(CKPT, "cpu")
new = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
P = dict(m.named_parameters())
assert set(new) <= set(P)
with torch.no_grad():
    [P[n].copy_(v) for n, v in new.items()]
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
S = m.state_dict()
changed = 0
for k, v in ck["model"].items():
    w = S["model." + k].to(v.dtype)
    changed += int(not torch.equal(w, v))
    ck["model"][k] = w.clone()
torch.save(ck, sys.argv[2])
print(len(new), "tuned tensors,", changed, "checkpoint entries changed ->", sys.argv[2])
