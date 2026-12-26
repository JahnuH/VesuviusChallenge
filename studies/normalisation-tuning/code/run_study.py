"""Runs the plan in PLAN.md. Resumable: finished runs are skipped. Stops at the gate if it fails."""

import subprocess, sys, json, os, time, numpy as np
from folds import FOLDS

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
PY = sys.executable
LR = ("0.002", "0.02")
SEEDS = (42, 43)
STEPS = 1000


def one(arm, f, lr, seed, null=False):
    n = f"{'null_' if null else ''}{arm}_{f}_lr{lr}_s{seed}"
    o = f"runs/{n}"
    if os.path.exists(o + ".json"):
        return
    sc, tr, _ = FOLDS[f]
    t = time.time()
    with open(o + ".log", "w") as L:
        a = subprocess.run(
            [PY, "-W", "ignore", HERE + "train.py", arm, lr, str(seed), str(STEPS), o, f"{sc}:{','.join(tr)}"]
            + (["--shift"] if null else []),
            stdout=L,
            stderr=subprocess.STDOUT,
        ).returncode
        if a == 0:
            a = subprocess.run(
                [PY, "-W", "ignore", HERE + "score.py", f, f"{o}_s{STEPS}.pt", o + ".json"],
                stdout=L,
                stderr=subprocess.STDOUT,
            ).returncode
    if a:
        print("FAILED", n, open(o + ".log").read()[-300:], flush=True)
        return
    r = json.load(open(o + ".json"))
    print(
        time.strftime("%H:%M"),
        n,
        {k: (round(v["auc"], 4) if isinstance(v, dict) else round(v, 4)) for k, v in r.items()},
        "%.1f min" % ((time.time() - t) / 60),
        flush=True,
    )


def get(n):
    p = f"runs/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def mean(r):
    return float(np.mean([v["auc"] for v in r.values() if isinstance(v, dict)]))


def pick(arm, f):
    s = {lr: np.mean([(get(f"{arm}_{f}_lr{lr}_s{x}") or {"inner": 0})["inner"] for x in SEEDS]) for lr in LR}
    return max(s, key=s.get)


for s in SEEDS:
    for f in FOLDS:
        for lr in LR:
            one("full", f, lr, s)
for f in FOLDS:
    one("full", f, pick("full", f), 42, null=True)
g = {}
n = {}
for f in FOLDS:
    b = mean(get(f"base_{f}"))
    lr = pick("full", f)
    g[f] = np.mean([mean(get(f"full_{f}_lr{lr}_s{s}")) for s in SEEDS]) - b
    n[f] = mean(get(f"null_full_{f}_lr{lr}_s42")) - b
    print("fold", f, "chosen lr", lr, "gain %+.4f" % g[f], "control %+.4f" % n[f])
G, N = np.mean(list(g.values())), np.mean(list(n.values()))
c = [G >= 0.03, (g["A"] + g["B"]) / 2 > 0 and (g["C"] + g["D"]) / 2 > 0, G - N >= 0.02]
print("GATE mean gain %+.4f control %+.4f" % (G, N), "rules", c, "PASS" if all(c) else "STOP", flush=True)
if not all(c):
    sys.exit(0)
for s in SEEDS:
    for arm in ("decoder", "norm", "stem"):
        for f in FOLDS:
            for lr in LR:
                one(arm, f, lr, s)
print("ALL DONE", flush=True)
