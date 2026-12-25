# Volumes published only as `.vcd3d.zarr`

Evidence for a fix to villa's `vc_reader`, prepared against villa main
`54e1f07ad` on macOS 27.3 (Apple M5 Max), Python 3.14.11, numpy 2.5.5.

| File | Contents |
|---|---|
| `reproduce.py` | Opens every volume in the live catalog; exits 1 on any failure |
| `before.txt` | Its output on villa main |
| `after.txt` | Its output with the patch |
| `fix.patch` | The patch and its tests |

`fix.patch` applies to villa, which is MIT licensed.
