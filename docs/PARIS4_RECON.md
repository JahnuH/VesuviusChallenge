# PHerc. Paris 4 reconnaissance

Read-only survey, 2026-12-26. Coordinates are level-0 voxels of the 2.4 µm volume
`20260411134726`. No recovered text or rendered image is included here.

## Where the title should be

**Target: the innermost 10 cm or so of the roll, windings 0 to about 6.6 from the
centre, over the full height that survives.** At 13 cm of height that is roughly
130 cm² of papyrus.

How this was determined:

1. The prize concerns the title at the end of the text, and this roll was wound
   with its end at the centre. The organisers' June 2024 map shows the last text
   columns in `20230702185753`, a final short column in `20231016151002`, then
   blank papyrus, a fold, and 3.9 cm to the "end of scroll".
2. The whole-scroll mesh `20260926044226` gives a distance from the inner end for
   every point of papyrus. Its inner 27.6 cm was read at full mesh resolution.
3. Ten rows of each of the other 81 meshes were matched to it. Points within 45
   voxels (108 µm) of that patch count as matches.

`20231016151002` spans 9.7 to about 21 cm from the inner end, and `20230702185753`
starts at 18.1 cm. That is the order the organisers' map gives, so the two agree.

| Segment | Name | cm from inner end (1st pct / median / 90th pct) | Share of sampled points within 12 cm |
|---|---|---|---|
| 20260602204401 | 5753_-7 | 1.0 / 5.8 / 7.7 | 75% |
| 20260603185441 | 5753_-6 | 2.0 / 7.5 / 9.6 | 76% |
| 20260603190005 | 5753_-5 | 1.0 / 9.2 / 11.5 | 78% |
| 20260603145540 | 5753_-4 | 2.1 / 11.1 / 13.4 | 65% |
| 20260701183124 | w010-027 | 0.8 / 14.1 / 25.3 | 28% |
| 20260623141924 | w010-027 | 1.3 / 14.2 / 25.3 | 29% |
| 20260603042357 | 5753_-3 | 2.2 / 13.2 / 16.2 | 13% |
| 20231016151002 | last text column | 9.7 / 16.0 / 20.6 | 12% |
| 20260926044226 | whole-scroll spiral | covers all of it | – |

Confidence:

- **High** that these segments cover the end of the roll.
- **Medium** that the title falls inside this 10 cm. It normally follows the main
  text, in the next column or under a short last one, so the lower part of
  `20231016151002` stays in scope too.
- **Low** on any exact position. The organisers report no detectable ink in the
  expected region so far, and say its top rows are physically missing.

Limits: the spiral is an automatic fit and may be wrong by a winding near the
fold. About a fifth of its rows are empty in the inner windings. The segments the
organisers used for their own 2024 title search are not in the catalog.

## Training data already in the region

The prize rules say ink model outputs of the title region should not overlap with
any training data. Checked for `ink_paris4_3d_4.8um_gambiarra`:

| Data | Total | Within 9.7 cm of the inner end | Within 12 cm |
|---|---|---|---|
| Ink scribbles | 2,929 | 0 | 0 |
| No-ink scribbles | 6,698 | 0 | 0 |
| Unlabelled CT blocks, `train` split | 16,091 | 154 | 207 |

Block counts use block centres within 128 voxels of the mesh. **No human label
falls in the region, but unlabelled CT from it is in the student's training
pool.** Whether that breaks the rule is a question for the organisers.

## The published ink model

`scrollprize/ink_paris4_3d_4.8um_gambiarra`: `model.safetensors`, 98 MB, MIT. The
code is only on villa's `ink-paris4-3d-gambiarra` branch. Input is a 128³ crop at
2.4 µm; output is 64³ logits at 4.8 µm.

**The network already runs on MPS.** The released weights load strictly and match
the CPU. Torch 2.16.0, batch 4, noise input:

| Convolutions | Precision | ms per crop | Largest logit error vs CPU float32 |
|---|---|---|---|
| CPU | float32 | 376 | – |
| torch MPS | float32 | 16.5 | 1.0e-04 |
| torch MPS | bf16 | **10.5** | 0.68 |
| villa replacement | float32 | 13.9 | 9.5e-05 |
| villa replacement | bf16 | 13.6 | 0.70 |

Logits ranged from −40 to 0. The bf16 error has not been compared with CUDA's own
bf16 error, or measured on real CT.

**The inference engine does not run on MPS.** What a port needs:

- `student.py`: a hard-coded `.cuda()` and `torch.autocast('cuda')`.
- `volume.py`: float64 in the percentile table, crop normalisation, logit encoding
  and the blending accumulators. All four raise `TypeError` on MPS. Each needs a
  float32 or CPU version, checked against the original output codes.
- `infer_volume.py`: the engine's `device` argument defaults to `'cuda'`.
- `bincount` and int64 `searchsorted` already work and match the CPU.
- The branch does not contain `mps_conv3d.py`, and for bf16 inference torch's own
  convolutions were faster anyway.

At 10.5 ms per crop, all 309 million crops of the volume would take about 37 days
before empty space is skipped. The title region is a few hours by a rough
estimate. Both count network time only. Training code was not assessed.

## All 82 segments

Area and radius come from ten sampled rows per mesh, so treat them as approximate.
Radius is the distance from the scroll's centre line. "2D" and "3D" mean published
ink predictions.

- **Eight segments have ink labels**, all in one set, `20260918`, each with a
  supervision mask.
- The `20260623` and `20260701` families cover the same windings; the second is
  taller.

| Segment | Name | Area cm² | z range | Radius mm (1st pct / median / 99th pct) | Ink |
|---|---|---|---|---|---|
| 20260926044226 | spiral-output-generation-19 | whole roll | 16099–70966 | all | 3D |
| 20260602204401 | 5753_-7 | 18 | 9778–65179 | 0.6 / 2.4 / 5.0 | 2D 3D |
| 20260603185441 | 5753_-6 | 28 | 9530–65845 | 0.9 / 2.7 / 5.7 | 2D 3D |
| 20260603190005 | 5753_-5 | 31 | 9430–65785 | 1.0 / 2.9 / 6.9 | 2D 3D |
| 20260603145540 | 5753_-4 | 34 | 9332–65803 | 1.1 / 3.2 / 7.0 | 2D 3D |
| 20260603042357 | 5753_-3 | 37 | 9264–65947 | 1.2 / 3.3 / 7.1 | 2D 3D |
| 20260603024952 | 5753_-2 | 38 | 9176–65890 | 1.3 / 3.5 / 6.9 | 2D 3D |
| 20260603193311 | 5753_-1_copy | 33 | 9134–65813 | 1.5 / 3.6 / 6.1 | 2D 3D |
| 20231016151002 |  | 68 | 48456–72027 | 2.1 / 3.6 / 6.0 | labels 2D 3D |
| 20260623141924 | w010-027 | 349 | 31901–64698 | 1.1 / 3.6 / 7.1 | 2D 3D |
| 20260701183124 | w010-027 | 538 | 17303–66503 | 1.0 / 3.7 / 7.0 | 2D 3D |
| 20260603005223 | 5753_-1 | 40 | 9093–65917 | 1.4 / 3.7 / 7.7 | 2D 3D |
| 20260602230115 | 20230702185753_v14 | 88 | 9621–74449 | 1.6 / 3.9 / 8.1 | 2D 3D |
| 20260602225659 | 5753_0 | 42 | 9085–66132 | 1.5 / 3.9 / 7.9 | 2D 3D |
| 20230702185753 |  | 77 | 34084–70420 | 1.7 / 4.1 / 6.5 | labels 2D 3D |
| 20231031143852 |  | 60 | 32120–56495 | 1.9 / 4.5 / 7.3 | labels 2D 3D |
| 20231106155351 |  | 75 | 32137–56555 | 2.2 / 5.1 / 8.2 | labels 2D 3D |
| 20231022170901 |  | 113 | 56506–72840 | 3.6 / 5.5 / 7.9 | 2D 3D |
| 20231221180251 |  | 58 | 31829–54673 | 2.4 / 5.6 / 8.9 | 2D 3D |
| 20260701183125 | w028-037 | 567 | 16947–67382 | 3.0 / 6.2 / 10.0 | 2D 3D |
| 20260623142658 | w028-037 | 374 | 31855–65383 | 3.0 / 6.3 / 10.2 | 2D 3D |
| 20231012184424 |  | 165 | 33634–69837 | 2.9 / 6.3 / 9.9 | labels 2D 3D |
| 20260604223808 | 20231210121321_v8 | 137 | 13929–63745 | 3.2 / 6.6 / 10.6 | 2D 3D |
| 20231210121321 |  | 85 | 33541–69896 | 3.2 / 6.9 / 10.4 | labels 2D 3D |
| 20231007101619 |  | 241 | 33364–70571 | 3.6 / 7.5 / 11.3 | labels 2D 3D |
| 20260701183126 | w038-045 | 622 | 16737–69548 | 4.0 / 8.0 / 12.7 | 2D 3D |
| 20260623143441 | w038-045 | 385 | 31599–66141 | 4.1 / 8.1 / 12.5 | 2D 3D |
| 20260603222816 | 20231005123336_v2_flatboi | 110 | 32889–68622 | 4.0 / 8.3 / 12.1 | 2D 3D |
| 20231005123336 |  | 148 | 45292–70904 | 5.7 / 8.4 / 12.2 | 2D 3D |
| 20230929220926 |  | 107 | 46593–70251 | 6.2 / 9.1 / 13.1 | labels 2D 3D |
| 20260623141135 | w046-052_jordi | 421 | 31606–66152 | 4.7 / 9.4 / 14.3 | 2D 3D |
| 20260701183127 | w046-052 | 656 | 16552–68989 | 4.6 / 9.5 / 14.6 | 2D 3D |
| 20260623144224 | w046-052 | 422 | 31569–66310 | 4.7 / 9.5 / 14.4 | 2D 3D |
| 20260623141649 | w053-058_jordi | 413 | 31480–66482 | 5.3 / 10.5 / 16.1 | 2D 3D |
| 20260623144957 | w053-058 | 412 | 31677–66500 | 5.4 / 10.7 / 16.3 | 2D 3D |
| 20260701183128 | w053-058 | 611 | 16885–68103 | 5.5 / 10.7 / 16.4 | 2D 3D |
| 20260623145652 | w059-063 | 380 | 31501–66543 | 6.0 / 11.7 / 17.9 | 2D 3D |
| 20260701183129 | w059-063 | 584 | 16731–68382 | 6.0 / 11.8 / 17.9 | 2D 3D |
| 20260701183130 | w064-068 | 638 | 16456–68271 | 6.3 / 12.6 / 19.3 | 2D 3D |
| 20260623150417 | w064-068 | 425 | 31588–67074 | 6.6 / 12.7 / 19.2 | 2D 3D |
| 20260701183131 | w069-072 | 543 | 16717–68482 | 6.9 / 13.3 / 20.5 | 2D 3D |
| 20260623151041 | w069-072 | 365 | 31942–67221 | 7.0 / 13.5 / 20.4 | 2D 3D |
| 20260623151729 | w073-076 | 386 | 31828–67398 | 7.4 / 14.2 / 21.5 | 2D 3D |
| 20260701183132 | w073-076 | 590 | 17123–71699 | 8.1 / 14.4 / 21.2 | 2D 3D |
| 20260623152443 | w077-080 | 410 | 32105–67616 | 7.8 / 14.9 / 22.6 | 2D 3D |
| 20260701183133 | w077-080 | 622 | 16894–71350 | 8.5 / 15.0 / 22.2 | 2D 3D |
| 20260623153216 | w081-084 | 434 | 31845–67742 | 8.3 / 15.7 / 23.7 | 2D 3D |
| 20260701183134 | w081-084 | 657 | 16854–71213 | 8.9 / 15.8 / 23.3 | 2D 3D |
| 20260623154006 | w085-088 | 448 | 31869–67449 | 8.8 / 16.5 / 24.6 | 2D 3D |
| 20260701183135 | w085-088 | 688 | 16982–71220 | 9.3 / 16.6 / 24.4 | 2D 3D |
| 20260623154617 | w089-091 | 354 | 31365–67630 | 9.4 / 17.3 / 25.4 | 2D 3D |
| 20260701183136 | w089-091 | 552 | 16582–71266 | 9.4 / 17.3 / 25.4 | 2D 3D |
| 20260701183137 | w092-094 | 566 | 16435–70761 | 9.5 / 18.0 / 26.0 | 2D 3D |
| 20260623155240 | w092-094 | 365 | 31358–67286 | 9.9 / 18.0 / 26.1 | 2D 3D |
| 20260701183138 | w095-097 | 584 | 16444–71692 | 9.9 / 18.4 / 26.6 | 2D 3D |
| 20260623155914 | w095-097 | 375 | 31053–67312 | 10.4 / 18.6 / 26.8 | 2D 3D |
| 20260701183139 | w098-100 | 594 | 16295–71715 | 10.1 / 19.0 / 27.1 | 2D 3D |
| 20260623160554 | w098-100 | 383 | 30648–67316 | 10.9 / 19.2 / 27.3 | 2D 3D |
| 20260701183140 | w101-103 | 601 | 16326–71126 | 10.4 / 19.5 / 27.4 | 2D 3D |
| 20260623161233 | w101-103 | 390 | 30825–67547 | 11.3 / 19.7 / 27.7 | 2D 3D |
| 20260701183141 | w104-106 | 607 | 16679–71493 | 11.0 / 20.1 / 28.0 | 2D 3D |
| 20260623161921 | w104-106 | 399 | 30546–67215 | 11.7 / 20.2 / 28.0 | 3D |
| 20260701183142 | w107-109 | 618 | 16925–71475 | 11.8 / 20.5 / 28.4 | 2D 3D |
| 20260623162614 | w107-109 | 411 | 30325–67541 | 12.1 / 20.7 / 28.5 | 2D 3D |
| 20260701183143 | w110-112 | 628 | 16948–71223 | 12.1 / 21.0 / 28.9 | 2D 3D |
| 20260623163339 | w110-112 | 420 | 30156–67662 | 12.5 / 21.2 / 28.8 | 2D 3D |
| 20260701183144 | w113-115 | 638 | 16917–71168 | 12.5 / 21.6 / 29.3 | 2D 3D |
| 20260623164141 | w113-115 | 425 | 30057–67430 | 13.0 / 21.7 / 29.2 | 2D 3D |
| 20260701183145 | w116-117 | 441 | 16627–71279 | 12.6 / 22.1 / 29.6 | 2D 3D |
| 20260623164704 | w116-117 | 288 | 30617–67687 | 13.5 / 22.2 / 29.4 | 2D 3D |
| 20260701183146 | w118-119 | 446 | 16528–71348 | 13.0 / 22.6 / 29.9 | 2D 3D |
| 20260623165230 | w118-119 | 288 | 30805–67683 | 13.9 / 22.6 / 29.7 | 2D 3D |
| 20260701183147 | w120-121 | 444 | 16873–71195 | 13.8 / 22.9 / 29.7 | 2D 3D |
| 20260623165742 | w120-121 | 287 | 31156–67595 | 14.2 / 22.9 / 30.1 | 2D 3D |
| 20260623170305 | w122-123 | 287 | 31624–67422 | 14.4 / 23.3 / 30.5 | 2D 3D |
| 20260701183148 | w122-123 | 458 | 15599–71222 | 13.6 / 23.4 / 30.5 | 2D 3D |
| 20260701183150 | w126-127 | 515 | 18328–71223 | 13.8 / 23.4 / 31.0 | 2D 3D |
| 20260701183149 | w124-125 | 468 | 17246–70501 | 14.5 / 23.6 / 31.1 | 2D 3D |
| 20260623171929 | w128-129 | 374 | 29218–67630 | 14.6 / 23.8 / 31.3 | 2D 3D |
| 20260623170833 | w124-125 | 296 | 31293–67281 | 14.5 / 23.8 / 30.9 | 2D 3D |
| 20260623171400 | w126-127 | 332 | 30451–67592 | 15.2 / 23.8 / 31.3 | 2D 3D |
| 20260701183151 | w128-129 | 504 | 16030–71570 | 15.0 / 24.2 / 31.7 | 2D 3D |
