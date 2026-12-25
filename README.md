# Vesuvius Challenge entry

A solo attempt at the [Vesuvius Challenge](https://scrollprize.org): reading the
carbonised Herculaneum scrolls from micro-CT without opening them.

## Goal

Win the **PHerc. Paris. 4 Title Prize ($50,000)** by **25 June 2027**, and
submit a **Progress Prize** entry every month along the way.

The First Letters Prize, the original target, closed on 25 December 2026.

## Status

Phase 0: environment and ground truth. No models have been trained.

## Layout

| Path | Contents |
|---|---|
| `src/` | Library code |
| `scripts/` | Runnable scripts |
| `docs/SETUP_LOG.md` | Every break in the documented macOS setup, with cause and fix |
| `docs/MPS_NOTES.md` | Measured PyTorch MPS op support |
| `manifests/training_regions.json` | Audit record of all data touched in training |
| `notebooks/` | Notebooks, committed with outputs cleared |
| `predictions/`, `outputs/` | Local only, never committed |

## Recovered text

Recovered text, and the code that produced it, is not published here without
written approval from the Vesuvius Challenge. Image files are git-ignored
across the whole repository for that reason.

## Data

Scroll data is CC BY-NC 4.0; Scrolls 1–4 and Fragments 1–6 fall under stricter
EduceLab terms. No scroll data is stored in this repository.
