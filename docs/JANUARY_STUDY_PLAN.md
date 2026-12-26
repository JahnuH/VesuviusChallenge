# Which part of the ink model has to change to read a new scroll?

Plan and pass/fail rules, written 26 December 2026, before any training run.

## Question
People adapt a released 9 µm ink model to a new scroll by retraining all of it. Is that necessary, or is a small
part enough? A small part needs less memory and time, and may be less likely to learn the training sheet by heart.

## What is already known
- Domenico Russo froze the encoder of reader-v3 and retuned only its decoder. After blending both with the original,
  that matched full retuning (PHerc0841 0.877 against 0.865). It was a general retune with one run per version, and
  not an adaptation to one scroll. ([scribble-pu](https://github.com/DomRusso2/scribble-pu))
- Lilian Devarieux found that adding PHerc0841 labels to a multi-scroll fine-tune gave about +0.02 AUC on other
  PHerc0841 sheets, and did not improve letter shape. ([vesuvius-841](https://github.com/liliandevarieux/vesuvius-841))
- Youssef Nader's PHerc1447 fine-tune scored slightly below its base model on held-out sheets (0.862 to 0.845 and
  0.810 to 0.803). ([dataset card](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces))
- We found no controlled comparison of model parts for adapting to one scroll.

## Setup
Start: `scrollprize/ink_9um`, seed 42, step 75,000. It was trained on neither test scroll.

| Version | What is trained | Values trained |
|---|---|---|
| full | everything | 34,546,498 |
| decoder | decoder and output layer | 4,322,465 |
| norm | scale and shift of the normalisation layers | 27,712 |
| stem | the 3D layers at the input | 7,425 |

| Fold | Trained on | Scored on |
|---|---|---|
| A | PHerc1447 w058 | PHerc1447 w060 |
| B | PHerc1447 w060 | PHerc1447 w058 |
| C | PHerc0841 w00 and ag144 | PHerc0841 ag174 |
| D | PHerc0841 ag174 | PHerc0841 w00 and ag144 |

w00 and ag144 nearly touch, so they always stay on the same side. Scored pixels within 24 voxels of a training label
are dropped.

- **Training:** villa's loss, augmentation and normalisation; SGD, batch 16, 1,000 steps, 200 warm-up steps.
- **Learning rate:** 0.002 (Devarieux's published setting) and 0.02, because small parts may need a higher rate. The
  choice is made per version and fold on a fifth of the *training* sheet kept back for it, never on the scored sheet.
- **Seeds:** 42 and 43.
- **Control:** full retraining with labels moved by 150 pixels, on every fold. Any gain it shows is not real reading.
- **Size:** 68 runs, roughly 4 to 5 hours with scoring, on an M5 Max with torch 2.16.0.

## Starting scores (released model, no training)
AUC inside the labelled area, in the layer order that suits each scroll. Ranges come from resampling 128 px blocks.

| Sheet | Labelled area | AUC | 95% range |
|---|---|---|---|
| PHerc1447 w058 | 2.88 cm² | 0.728 | 0.693 to 0.760 |
| PHerc1447 w060 | 2.41 cm² | 0.637 | 0.614 to 0.673 |
| PHerc0841 w00 | 1.40 cm² | 0.756 | 0.714 to 0.799 |
| PHerc0841 ag144 | 0.86 cm² | 0.695 | 0.623 to 0.751 |
| PHerc0841 ag174 | 1.12 cm² | 0.724 | 0.670 to 0.780 |

## Rules
**Gate. Stop unless all three hold:**
1. Full retraining beats the released model by at least 0.03 AUC, averaged over the four folds.
2. It gains on both scrolls.
3. It beats the moved-label control by at least 0.02.

**Verdict for each small part,** from its difference to full retraining, averaged over folds and seeds, with a 95%
range from resampling blocks within each sheet:
- **As good:** the low end of the range is above -0.03.
- **Worse:** the high end is below 0.
- **Undecided:** anything else. Reported as undecided, not as a tie.

If the range is too wide to give any verdict, we add seeds once, up to four, and then stop.

**Also reported, whatever they show:** false ink (share of blank papyrus marked when 80% of ink is found), stroke
shape using Devarieux's elongation measure, time and memory, side-by-side images, and
[reader-v5](https://github.com/DomRusso2/reader-v5) untouched on the same pixels.

## If the gate passes
Repeat on PHerc0009B and PHerc0500P2, and measure how little labelled area is enough.

## Known weaknesses
- Two scrolls and five sheets is a small sample, and the ranges do not cover how a third scroll would behave.
- The PHerc1447 sheets are neighbouring windings, so fold A and B results may flatter every version equally.
- PHerc0841 labels were moved from a finer scan by scaling the canvas.
- `ink_9um` is no longer the strongest model. If adapting it cannot reach reader-v5 untouched, the practical value is
  limited to what it says about the method.
- AUC does not measure legibility. No version will be called more readable on AUC alone.
