#!/usr/bin/env python3
"""List the public samples, then one sample's volumes, resolutions and segments.

Everything is discovered from the live catalog; no scan ID is written here.

Usage: python scripts/list_catalog.py [SAMPLE] [--crop]
"""

import argparse
import time

from vc_reader import ScrollSource, load
from vc_reader.reader import open_group, open_zarr

ap = argparse.ArgumentParser()
ap.add_argument("sample", nargs="?", help="sample to detail, e.g. an ID printed by the listing")
ap.add_argument("--crop", action="store_true", help="also stream a 128³ crop from each volume, twice, through cache/")
args = ap.parse_args()

catalog = load(refresh=True)
if not args.sample:
    samples = list(catalog.samples)
    print(f"{len(samples)} samples\n{'sample':<18}{'type':<10}{'volumes':>8}{'segments':>10}{'labels':>8}")
    for s in samples:
        print(f"{s.id:<18}{s.type:<10}{len(s.volumes):>8}{len(s.segments):>10}{len(s.labels):>8}")
    raise SystemExit


def location(v):
    """URL of a volume's CT data. Some volumes exist only as .vcd3d.zarr, for which v.source raises."""
    urls = {a.artifact_kind: a.source.storage.location for a in v.artifacts if a.artifact_kind.startswith("ome-zarr")}
    return urls.get("ome-zarr") or urls["ome-zarr-vcd3d"]


scroll = ScrollSource(args.sample, catalog=catalog)
for v in scroll.volumes:
    url = location(v)
    print(f"\nvolume {v.id}  {v.pixel_size_um} um  {v.energy_kev} keV  segments: {len(v.segments)}\n  {url}")
    group = open_group(url)
    for key in sorted(k for k in group if k.isdigit()):
        a = group[key]
        print(f"  level {key}: {v.pixel_size_um * 2 ** int(key):8.3f} um (nominal)  zyx {a.shape}  chunks {a.chunks}  {a.dtype}")
    if args.crop:
        for attempt in ("first read", "re-opened, from cache"):
            a = open_zarr(url, level=0, cache_dir="cache")
            z, y, x = (n // 2 for n in a.shape)
            t = time.perf_counter()
            c = a[z : z + 128, y : y + 128, x : x + 128]
            print(f"  crop {c.shape} {attempt}: {time.perf_counter() - t:.2f} s, min {c.min()} mean {c.mean():.1f} max {c.max()}")
print(f"\n{len(scroll.segments)} segments")
for s in scroll.segments:
    print(" ", s.id, "labels:", len(s.labels))
