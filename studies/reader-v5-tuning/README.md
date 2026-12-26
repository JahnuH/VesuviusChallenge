# Tuning Reader V5's normalisation layers to a new scroll: no useful gain

Tuning only the normalisation layers [worked for `ink_9um`](../normalisation-tuning/README.md). On
[Reader V5](https://github.com/DomRusso2/reader-v5), which is already much stronger, it did not: the average gain on
unseen sheets was **+0.005 AUC**, with a 95% range of -0.004 to +0.014. The pass mark was +0.02, so the test stopped after its first stage, as
[planned](PLAN.md).

| Tuned on, then scored on | Untouched | Gain at rate 0.002 | Gain at rate 0.0005 |
|---|---|---|---|
| PHerc1447: w058, then w060 | 0.821 | **+0.014** | +0.030 |
| PHerc1447: w060, then w058 | 0.875 | **+0.002** | -0.003 |
| PHerc0841: w00 and ag144, then ag174 | 0.862 | -0.013 | **+0.003** |
| PHerc0841: ag174, then w00 and ag144 | 0.889 | -0.011 | **+0.003** |

Bold marks the rate chosen by the plan's rule, which never looks at the scored sheet. Using 0.0005 everywhere would have
averaged +0.008, also below the pass mark. Every score is in [scores.csv](scores.csv).

| Rule for continuing | Result |
|---|---|
| Average gain of at least 0.02 AUC | No: +0.005 |
| Both scrolls gain | Yes, barely |
| 95% range stays above 0 | No: it starts at -0.004 |

## What it means
For these two scrolls, use Reader V5 as released. Tuning on one labelled sheet is not worth the effort by this method.

## Limits
- One seed, two scrolls and five sheets. Full retraining of Reader V5 was not tested, because the plan stopped first.
- One fold gained +0.030 at the gentler rate. That is a single result, seen after the fact, and not evidence on its own.

8 runs of 600 steps, torch 2.16.0, Apple M5 Max. The text was written with an AI assistant.
