# Adapting an ink model to a new scroll by tuning 0.08% of it

To adapt the released 9 µm ink model to a new scroll, retraining only its normalisation layers worked as well as
retraining the whole model: 27,712 values instead of 34.5 million. Tested on two scrolls and five sheets, in 68 runs.

**What you can do with it:** label one sheet and tune for about three minutes on a laptop. The result is a normal
`ink_9um` checkpoint that villa's inference loads.

**What it is not:** a better ink reader than what exists. [Reader V5](https://github.com/DomRusso2/reader-v5), untouched,
beats every version here. The finding is about how to adapt a model.

## Result
Average AUC gain over the released model on sheets the model was not tuned on:

| What was retrained | Values | AUC gain | Against full retraining (95% range) | Verdict | Time per run | GPU memory |
|---|---|---|---|---|---|---|
| Everything | 34,546,498 | +0.063 | | | 4.3 min | 6.7 GB |
| **Normalisation layers** | **27,712** | **+0.084** | **+0.011 to +0.033** | **as good** | 3.0 min | 5.6 GB |
| Decoder | 4,322,465 | +0.021 | -0.056 to -0.028 | worse | 1.3 min | 2.4 GB |
| 3D input layers | 7,425 | +0.024 | -0.056 to -0.024 | worse | 3.8 min | 5.6 GB |

Every score is in [scores.csv](scores.csv). The verdict rules were [written down and committed before the first
run](PLAN.md).

| Tuned on, then scored on | Released | Full | Normalisation | Reader V5, untouched |
|---|---|---|---|---|
| PHerc1447: w058, then w060 | 0.636 | 0.720 | **0.740** | 0.821 |
| PHerc1447: w060, then w058 | 0.727 | **0.823** | 0.812 | 0.875 |
| PHerc0841: w00 and ag144, then ag174 | 0.721 | 0.789 | **0.794** | 0.862 |
| PHerc0841: ag174, then w00 and ag144 | 0.726 | 0.730 | **0.800** | 0.889 |

The last row had the least training data (1.12 cm² of labels) and shows the largest difference. Full retraining scored
higher on kept-back parts of its own training sheet, but not on new sheets, which looks like memorising.

At a setting that finds 80% of the ink, the share of blank papyrus marked as ink fell from 57% (released) to 45% (full)
and 41% (normalisation). Reader V5 marks 24%.

## Side by side
Each image shows the part of the sheet with the most labelled ink. Black is ink. Grey areas have no published label and
are left out.

**PHerc1447 w058**
![PHerc1447 w058: scan, label, released model, full retraining, normalisation only, Reader V5](images/pherc1447-w058.png)

**PHerc1447 w060**
![PHerc1447 w060: scan, label, released model, full retraining, normalisation only, Reader V5](images/pherc1447-w060.png)

**PHerc0841 ag174**
![PHerc0841 ag174: scan, label, released model, full retraining, normalisation only, Reader V5](images/pherc0841-ag174.png)

**PHerc0841 ag144**
![PHerc0841 ag144: scan, label, released model, full retraining, normalisation only, Reader V5](images/pherc0841-ag144.png)

**PHerc0841 w00**
![PHerc0841 w00: scan, label, released model, full retraining, normalisation only, Reader V5](images/pherc0841-w00.png)

The tuned models show more of the ink than the released one, but still mostly as blobs. On Lilian Devarieux's
stroke-shape measure, normalisation tuning (18.1) was no better than the released model (19.1); the labels score 32.7.
**We do not claim that tuning makes the text easier to read.**

## Try the tuned values
[`tuned/`](tuned/) has the tuned normalisation values from four runs, 156 KB each, all at learning rate 0.002 and seed 42. You
need a clone of [villa](https://github.com/ScrollPrize/villa) with its ink-detection dependencies, torch 2.14 or newer,
and the `ink_9um` seed 42 checkpoint at step 75,000 from
[scrollprize/ink_9um](https://huggingface.co/scrollprize/ink_9um).

```sh
export VILLA=/path/to/villa INK9UM=/path/to/step-075000.pth
python code/export_checkpoint.py tuned/pherc1447-from-w058.pt tuned.pth      # a normal checkpoint for villa
```

| File | Tuned on |
|---|---|
| `pherc1447-from-w058.pt` | PHerc1447 w058 |
| `pherc1447-from-w060.pt` | PHerc1447 w060 |
| `pherc0841-from-w00-ag144.pt` | PHerc0841 w00 and ag144 |
| `pherc0841-from-ag174.pt` | PHerc0841 ag174 |

PHerc1447 is read with its layers reversed.

## Tune it yourself
Run these from this folder. The scripts expect an Apple GPU (`mps`).

```sh
python code/fetch_pherc1447.py                                    # about 1 GB
mkdir -p runs
python code/train.py norm 0.002 42 1000 runs/mine 1447:w058       # about 3 minutes on an M5 Max
python code/export_checkpoint.py runs/mine_s1000.pt mine.pth
```

Use a learning rate of 0.002. At 0.02, normalisation tuning lost up to 0.12 AUC on one test. For your own sheet, add
it to `load` in [`common.py`](code/common.py).

To repeat the whole study, which takes about 4 hours:

```sh
for s in w00 ag144 ag174; do python code/fetch_pherc0841.py $s; done    # needs vc_reader
python code/make_exclusion_masks.py
for f in A B C D; do python code/score.py $f none runs/base_$f.json; done
python code/run_study.py
python code/verdicts.py
```

`score_reader_v5.py`, `stroke_shape.py` and `make_images.py` produce the Reader V5 scores, the shape measure and the
images.

## How it was tested
- Start: `scrollprize/ink_9um`, seed 42, step 75,000, trained on neither scroll.
- villa's loss, augmentation and input normalisation. SGD, batch 16, 1,000 steps, two learning rates, two seeds.
- The learning rate was chosen on kept-back parts of the training sheet, never on the scored sheet.
- Scored pixels within 24 voxels of a training label were dropped.
- Ranges come from resampling 128 px blocks within each sheet. torch 2.16.0, Apple M5 Max.

## Limits
- Two scrolls and five small sheets. The ranges do not cover how a third scroll would behave.
- "As good" is the claim, not "better". Full retraining may improve with a gentler learning rate than the two tested.
- On PHerc1447 the two sheets are neighbouring windings, which may flatter every version.
- The control with misplaced labels fell to chance, so beating it says little about noise.
- With 0.002 for every run instead of the chosen rate, the gains are +0.067 (full) and +0.085 (normalisation), and the
  verdicts do not change.

## Earlier work this builds on
- Domenico Russo froze the encoder of Reader V3 in [ScribblePU](https://github.com/DomRusso2/scribble-pu) and matched
  full retuning. That was a general retune. When adapting to one new scroll, decoder-only was clearly worse here.
- Lilian Devarieux's [vesuvius-841](https://github.com/liliandevarieux/vesuvius-841) measured same-scroll fine-tuning on
  PHerc0841.

## Data and licences
- Code: MIT.
- Tuned values and images: CC BY-NC 4.0, because they come from scroll data.
- Scans and PHerc0841 labels: Vesuvius Challenge open data, CC BY-NC 4.0.
- PHerc1447 surfaces and labels: [Youssef Nader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces),
  CC BY-NC 4.0.

No reserved region was used. Every training region is listed in the [manifest](../../manifests/training_regions.json).

The code and this text were written with an AI assistant.
