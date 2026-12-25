#!/usr/bin/env python3
"""Open every volume of the live Open Data catalog through vc_reader's catalog API.

Volumes published only as .vcd3d.zarr have no default source on villa main 54e1f07ad.
Exits 1 if any published volume cannot be opened, or if a check on real CT data fails.

Usage: python reproduce.py VILLA_CHECKOUT   (for the Grand Prize volume list)
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from vc_reader import load
from vc_reader.reader import open_zarr

prizes = json.loads((Path(sys.argv[1]) / "scrollprize.org/src/data/prizeEligibility.json").read_text())
grand_prize = {v: i for r in prizes["grand-prize-2027"] for i, v in enumerate(r["volumes"])}  # 0 is the original

catalog = load(refresh=True)
published = []  # (volume, {artifact kind: URL})
for sample in catalog.samples:
    for v in sample.volumes.filter(include_superseded=True):
        urls = {a.artifact_kind: a.source.storage.location for a in v.artifacts if a.artifact_kind.startswith("ome-zarr")}
        if urls:
            published.append((v, urls))

failed, wrong_format = [], []
for v, urls in published:
    try:
        kind = v.source.artifact_kind
    except Exception as e:
        failed.append((v, f"{type(e).__name__}: {e}"))
    else:
        if kind != ("ome-zarr" if "ome-zarr" in urls else "ome-zarr-vcd3d"):
            wrong_format.append(v.id)

both = sum(len(u) == 2 for _, u in published)
print(f"{len(published)} published volumes: {both} in both formats, "
      f"{sum(set(u) == {'ome-zarr'} for _, u in published)} plain only, "
      f"{sum(set(u) == {'ome-zarr-vcd3d'} for _, u in published)} .vcd3d.zarr only")
print(f"volume.source fails: {len(failed)}")
for v, error in failed:
    role = {None: "", 0: "Grand Prize original"}.get(grand_prize.get(v.id), "Grand Prize alternate")
    print(f"  {v.scroll.id:<12} {v.id}  {v.pixel_size_um} um  {role:<22} {error}")
bad_ids = {v.id for v, _ in failed}
alternates = [v for v, i in grand_prize.items() if i > 0]
print(f"Grand Prize alternates that fail: {sum(a in bad_ids for a in alternates)} of {len(alternates)}")
print(f"volumes resolved to the wrong format: {len(wrong_format)} {wrong_format}")

# Real CT, through volume.open(), against the same crop read by URL.
only = [(v, u["ome-zarr-vcd3d"]) for v, u in published if set(u) == {"ome-zarr-vcd3d"}]


def read(item):
    v, url = item
    direct = open_zarr(url, level=3)
    # The centre can fall in a gap or outside the papyrus, so take the brightest 64-voxel
    # block near the middle, chosen on the 4x coarser level 5.
    coarse = open_zarr(url, level=5)
    start = [n * 3 // 8 // 16 * 16 for n in coarse.shape]
    mid = coarse[tuple(slice(s, s + max(16, n // 4 // 16 * 16)) for s, n in zip(start, coarse.shape))]
    if not mid.any():  # nothing in the middle: search the whole level
        start = [0, 0, 0]
        mid = coarse[tuple(slice(0, n // 16 * 16) for n in coarse.shape)]
    blocks = mid.reshape(mid.shape[0] // 16, 16, mid.shape[1] // 16, 16, mid.shape[2] // 16, 16).mean((1, 3, 5))
    best = np.unravel_index(blocks.argmax(), blocks.shape)
    box = tuple(slice((s + 16 * k) * 4, (s + 16 * k) * 4 + 64) for s, k in zip(start, best))
    want = direct[box]
    try:
        got = v.level(3).open()[box]
    except Exception as e:
        return v, f"{type(e).__name__}: {e}", want
    return v, "identical" if np.array_equal(got, want) else "DIFFERENT", want


with ThreadPoolExecutor(8) as pool:
    results = list(pool.map(read, only))
print("\nReading a 64-voxel crop of level 3 through volume.level(3).open():")
for v, outcome, want in results:
    print(f"  {v.scroll.id:<12} {v.id}  by URL: {want.shape} mean {want.mean():6.1f}   catalog: {outcome}")
read_ok = all(r[1] == "identical" for r in results)

missing = [v.id for v, _ in only if v.id not in {m.volume.id for m in v.scroll.volumes.filter(include_superseded=True).at_resolution(v.pixel_size_um)}]
print(f"\nleft out of at_resolution(own voxel size): {len(missing)} of {len(only)}")
ok = not failed and not wrong_format and read_ok and not missing
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(not ok)
