# Vesuvius Challenge: ink-model tuning, catalog fix and Apple Silicon notes

Work towards the [Vesuvius Challenge](https://scrollprize.org), which reads the
carbonised Herculaneum scrolls from micro-CT without opening them.

## Adapting an ink model by tuning 0.08% of it

To adapt the released 9 µm ink model to a new scroll, retraining only its normalisation layers (27,712 values) worked
as well as retraining all 34.5 million. This is an average over 68 runs on two scrolls and five sheets. The code, tuned values,
side-by-side images, every score and the limits are in [`studies/normalisation-tuning/`](studies/normalisation-tuning/).

## 27 scans the catalog cannot open

On 26 December 2026, 27 of the 104 scans in the open-data catalog failed to open
through `vc_reader`, the Vesuvius Challenge's data library. They include all 10
alternate volumes for the 2027 Grand Prize. A small patch fixes all 27.

| | villa main `54e1f07ad` | With the patch |
|---|---|---|
| Scans that fail to open | 27 | 0 |
| Grand Prize alternates that fail | 10 of 10 | 0 of 10 |

The patch, a script that reproduces the failure on the live catalog, and its output
before and after are in
[`evidence/vcd3d-only-volumes/`](evidence/vcd3d-only-volumes/).

## Also here

| Path | Contents |
|---|---|
| [`docs/SETUP_LOG.md`](docs/SETUP_LOG.md) | What broke in the documented setup on macOS, with causes and fixes |
| [`docs/MPS_NOTES.md`](docs/MPS_NOTES.md) | Measured speed and accuracy of 3D convolutions, ink inference and fine-tuning on an Apple GPU |
| [`docs/PARIS4_RECON.md`](docs/PARIS4_RECON.md) | Survey of the 82 published segments of PHerc. Paris 4 |
| [`scripts/list_catalog.py`](scripts/list_catalog.py) | Lists every published scan, resolution and segment at runtime |
| [`scripts/mps_op_probe.py`](scripts/mps_op_probe.py) | Checks which 3D operations run natively on an Apple GPU |
| [`scripts/mps_grad_parity.py`](scripts/mps_grad_parity.py) | Compares gradients of villa's Apple GPU convolutions with torch's |
| [`manifests/training_regions.json`](manifests/training_regions.json) | Every scroll region used for training or scoring |
| [`studies/reader-v5-tuning/`](studies/reader-v5-tuning/PLAN.md) | Plan for the same test on Reader V5, in progress |

## Setup

Python 3.14 on macOS. `docs/SETUP_LOG.md` lists the Homebrew packages `vc_reader`
needs. Then:

```sh
pip install -r requirements.txt
pip install "vc-reader @ git+https://github.com/ScrollPrize/villa.git#subdirectory=vc_reader" \
    --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF
python scripts/list_catalog.py PHerc0125
```

## Recovered text

No unread text is published here. The images in `studies/` show only places whose ink labels were already public, and
everything outside those labels is greyed out.

## Licence and data

Code is MIT. No scans are stored here. Measurements, images and tuned values come from Vesuvius
Challenge open data and stay under its licence, CC BY-NC 4.0. PHerc. Paris 4 is part of EduceLab-Scrolls:
Parsons et al. (2023), *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum
Papyri using X-ray CT*, [arXiv:2304.02084](https://arxiv.org/abs/2304.02084).
