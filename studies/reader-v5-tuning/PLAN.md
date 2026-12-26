# Can a small part of Reader V5 be tuned to a new scroll?

Plan and pass/fail rules, written 26 December 2026, before any Reader V5 training. It follows
[the normalisation-tuning study](../normalisation-tuning/README.md), in which tuning only the normalisation layers of `ink_9um` was as good as
retraining all of it, and Reader V5 untouched beat both.

## Question
Reader V5 is the strongest model we have scored. Does tuning only its normalisation layers on one labelled sheet
improve it on other sheets of the same scroll?

## Setup
The folds, scored pixels, excluded pixels, layer order and kept-back areas are the same as in the first study.
By its author's account, Reader V5 was trained on neither PHerc1447 nor PHerc0841.

| Version | Values trained |
|---|---|
| norm | 47,120 |
| full | 64,447,907 |

- **Training:** 600 steps of two 384 px tiles, 60 warm-up steps, SGD. BCE and Dice loss as Reader V5's author describes,
  without label smoothing; villa's augmentation; Reader V5's own normalisation of the input.
- **Learning rate:** 0.002 and 0.0005, chosen per version and fold on the kept-back part of the training sheet. The higher
  rate of the first study (0.02) is dropped because it often did harm there.
- **Scoring:** Reader V5's own code, default settings, one pass.

## Starting scores (Reader V5 untouched)
| Sheet | AUC | False ink at 80% of ink found |
|---|---|---|
| PHerc1447 w058 | 0.875 | 21% |
| PHerc1447 w060 | 0.821 | 34% |
| PHerc0841 w00 | 0.938 | 9% |
| PHerc0841 ag144 | 0.840 | 29% |
| PHerc0841 ag174 | 0.862 | 21% |

## Rules
**Stage 1: norm only, seed 42, both rates, four folds (8 runs).** Continue only if all three hold for the chosen rates:
1. The average gain over untouched Reader V5 is at least 0.02 AUC.
2. Both scrolls gain.
3. The low end of the 95% range from resampling blocks is above 0.

If not, we stop and report that this did not improve Reader V5.

**Stage 2: norm with seed 43, and full with seeds 42 and 43.** The verdict rules are those of the first study: norm is
"as good" if the low end of its range against full is above -0.03, and "worse" if the high end is below 0.
The gain in rule 1 must also hold on the average of both seeds.

**Fairness check on the first study:** full retraining of `ink_9um` at 0.0005, both seeds, four folds. Reported as an
addition. It does not replace the planned verdict.

## Known weaknesses
- Same two scrolls and five sheets as before, so this is not a test on new ground.
- We chose this test after seeing the first results on the same sheets.
- There is less room to improve: Reader V5 already scores 0.82 to 0.94, and labels drawn by hand set a ceiling below 1.
- AUC does not measure legibility. Images will be compared, but not published without permission.
