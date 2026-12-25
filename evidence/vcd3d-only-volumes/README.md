# 27 published scans cannot be opened through the catalog

On 26 December 2026, 27 of the 104 scans in the open-data catalog failed to open
through `vc_reader`'s catalog. They include **all 10 alternate volumes for the 2027
Grand Prize**: PHerc 0125, 0191, 0211, 0257, 0268, 0358, 0813, 1203, 1218 and 1447.

| Live catalog, 104 volumes | villa main `54e1f07ad` | With the patch |
|---|---|---|
| `volume.source` and `volume.level(n).open()` fail | 27 | 0 |
| Grand Prize alternates that fail | 10 of 10 | 0 of 10 |
| Left out of `volumes.at_resolution(...)`, with no error | 27 | 0 |
| Crops that match a direct read of the same file | none could be read | 27 of 27 |

What someone sees on main:

```
NotFoundError: criteria: 0 matches; candidates: []
```

These scans were released only as `.vcd3d.zarr`. The catalog treats only a plain
`.zarr` as a volume's image, so it finds none. The patch uses the compressed copy
when no plain one exists. Volumes with a plain copy still open that one.

A workaround exists: `open_zarr(<artifact URL>)` reads these files on main today.
The catalog does not point to it.

| File | Contents |
|---|---|
| `reproduce.py` | Opens every volume in the live catalog and reads real CT from the 27; exits 1 on any failure |
| `before.txt` | Its output on villa main |
| `after.txt` | Its output with the patch |
| `fix.patch` | The patch and its tests |

Run on macOS 27.3 (Apple M5 Max), Python 3.14.11, numpy 2.5.5. `fix.patch`
applies to villa, which is MIT licensed. Scan data: Vesuvius Challenge open data,
CC BY-NC 4.0.
