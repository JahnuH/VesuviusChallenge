# Setup log

Every place the documented workflow broke on this machine, with the error,
the cause and the fix. Entries are written before the fix is attempted.

**Machine:** MacBook Pro M5 Max, 48 GB, macOS 27.3 (26C62), Apple clang 21.0.0,
Homebrew 7.0.21. **villa commit:** `54e1f07ad8097953035351f4b1db834ee1d59c99`.
**Python:** 3.14.11 (uv-managed), virtual environment at `.venv`.

## Break 1: `vc-reader` fails to configure, `nlohmann_json` not found (2026-12-25)

Command, as documented in `vesuvius/README.md`:

```sh
pip install "vc-reader @ git+https://github.com/ScrollPrize/villa.git#subdirectory=vc_reader" \
    --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF
```

Error:

```
CMake Error at CMakeLists.txt:45 (find_package):
  Could not find a package configuration file provided by "nlohmann_json"
```

**Cause:** the README lists native prerequisites for Ubuntu/Debian only. None
of the Homebrew equivalents were installed (`zstd`, `lz4`, `sqlite` already were).

**Fix:** six Homebrew formulae, on top of `zstd` and `lz4`:

```sh
brew install nlohmann-json boost concurrentqueue c-blosc c-blosc2 libtiff zstd lz4
```

The list was found by running CMake configure repeatedly and installing one
formula each time, only when configure named it as missing:

| Round | CMake stopped at | Formula that fixed it |
|---|---|---|
| 1 | `nlohmann_json` package config | `nlohmann-json` 3.12.0 |
| 2 | `Boost_INCLUDE_DIR` | `boost` 1.92.0 |
| 3 | `concurrentqueue` package config | `concurrentqueue` 1.0.5 |
| 4 | pkg-config `blosc` | `c-blosc` 1.21.7 |
| 5 | pkg-config `blosc2>=2.13` | `c-blosc2` 3.10.1 |
| 6 | `TIFF_LIBRARY` | `libtiff` 4.7.2 (also pulls in `jpeg-turbo`, `libpng`, `giflib`, `webp`) |
| 7 | configure succeeded | |

How the Ubuntu list in `vesuvius/README.md` maps to this Mac:

| Ubuntu package | On macOS |
|---|---|
| `libblosc-dev`, `libblosc2-dev`, `libboost-dev`, `libconcurrentqueue-dev`, `nlohmann-json3-dev`, `libtiff-dev` | Homebrew, as above |
| `libpng-dev`, `libjpeg-dev` | Needed, but installed as dependencies of `libtiff` |
| `libzstd-dev`, `liblz4-dev` | Needed; `zstd` 1.6.0 and `lz4` 1.11.1 were already installed here |
| `libcurl4-openssl-dev`, `zlib1g-dev`, `libsqlite3-dev` | Not needed: CMake uses the macOS SDK's copies |
| `pkg-config` | `pkgconf`, installed here together with `cmake` and `ninja` before the loop, so its necessity was not tested on its own |

**Qt6 was not needed** for `vc_reader` with CUDA off: configure never looked for it.

With those installed, both documented commands ran unchanged and `pip check` is
clean: `vc-reader` 0.1.0 in 91 s (including the clone) and
`vesuvius[volume-only]` in 54 s.

**Trap:** the monorepo build of `vesuvius` reports version 0.2.4, the same
number as the incompatible PyPI release, so the version number cannot tell them
apart. Having `vc_reader` installed beside it is the sign of the right one.

## Break 2: `volume.source` raises `NotFoundError` on a December 2026 volume (2026-12-25)

`ScrollSource('PHerc0125').volumes`, third entry (`20261223220532`):

```
File "scripts/list_catalog.py", line 30:  url = v.source.storage.location
vc_reader.errors.NotFoundError: criteria: 0 matches; candidates: []
```

**Cause** (corrected 2026-12-26; the first version of this entry blamed
`preferredVolumeArtifact` in `catalog.cpp`, which in fact falls back to any
zarr): 27 catalog volumes, dated 22-23 December 2026, are published only as
`.vcd3d.zarr` (catalog type `ome-zarr-vcd3d`). `adapt()` and `assetKind()` in
`vc_reader/src/cpp/browsing.cpp` accept only `ome-zarr` as a volume's CT image,
so these volumes have none. The data itself is fine: `open_group` and
`open_zarr` read it.

On `PHerc0125/20261223220532`, vc_reader 0.1.0 at villa `54e1f07ad`:

| Call | Result |
|---|---|
| `v.source`, `v.open()`, `v.level(1).open()` | `NotFoundError: criteria: 0 matches` |
| `s.volumes.at_resolution(18.724)` | Leaves the volume out, with no error |
| `open_zarr(<artifact URL>, level=0)` | Works; 128³ crop read in 2.7 s |

**Workaround:** take the URL from `v.artifacts`, as `location()` does in
`scripts/list_catalog.py`. **Upstream:** not fixed on villa main as of
2026-12-25, and issue and PR searches found no report. A patch, tests and
before/after output are in `evidence/vcd3d-only-volumes/`.

## Break 3: vc_reader's native test build fails with Apple clang (2026-12-26)

`cmake -DVC_READER_BUILD_NATIVE_TESTS=ON`, then a full build:

```
benchmarks/cache_contention.cpp:86:33: error: no matching function for call to 'max'
  count.overshoot=std::max(count.overshoot,bytes>budget?bytes-budget:0);
```

**Cause:** `std::max` gets two different integer types, `uint64_t` (`unsigned
long long` on macOS) and `size_t` (`unsigned long`). On Linux they are the same
type. **Workaround:** build only the test targets needed, for example
`--target test_native_sources`. **Upstream:** not fixed or reported by us.

## Break 4: the Paris 4 ink model's inference engine fails on MPS

**Where:** villa branch `ink-paris4-3d-gambiarra` (`c9ca2dc52`),
`vesuvius/src/vesuvius/ink_detection/paris4_3d_gambiarra/volume.py`, torch 2.16.0.

**Error:** `TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS
framework doesn't support float64.` Raised by `Percentiles`, `normalize_batch`,
`encode` and the float64 blending accumulators.

**Cause:** MPS has no float64. `student.py` also hard-codes `.cuda()` and
`torch.autocast('cuda')`. The network itself runs on MPS and matches the CPU.

**Fix:** not started. See `docs/PARIS4_RECON.md`.

## Break 5: the ink tutorial's documented install fails on macOS (2026-12-26)

**Command** (tutorial 5, "Setting up the pipeline"), in `villa/vesuvius` at
`54e1f07ad`: `uv sync --extra models`, run here with `--frozen`.

```
error: Failed to build `volume-cartographer`
  Could not find a package configuration file provided by "Ceres"
hint: `volume-cartographer` was included because `vesuvius[models]` depends on it
```

**Cause:** the `models` extra builds volume-cartographer from source, which needs
native libraries the tutorial does not mention. No environment is installed.

**villa's own workaround is not enough here.** `vesuvius/README.md` suggests
`--no-install-package volume-cartographer`. That fails on the next package,
`vc-object-store`: `Could not find a package configuration file provided by
"OpenCV"`. Ceres and OpenCV were not in the Homebrew list from Break 1.
