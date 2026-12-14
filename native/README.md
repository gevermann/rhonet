# Native C & Apple Silicon Metal Walker Kernels

Drop-in native accelerators for `rhonet.ec.BatchWalker` implementing the exact
`rhonet-v1` `r`-adding walk (bit-identical to `rhonet/ec.py` and verified against
`spec/vectors.json`, `rounds/eccp97.json`, and 131-bit `Curve131Fixture`).

## Implementations

- **`rhonet_cpu.c`** — 2-limb (`uint64_t[2]`) CIOS Montgomery arithmetic with
  Montgomery batch inversion (Binary Extended GCD) and `pthread` multi-threading.
  Builds on macOS (`librhonet_cpu.dylib`) and Linux (`librhonet_cpu.so`).
- **`rhonet_metal.metal` + `rhonet_metal.m`** — Apple Silicon Metal GPU kernels
  using 32-lane AoSoA limb-tiled unified memory (`MTLResourceStorageModeShared`),
  low-register unrolled CIOS Montgomery multiplication, 1-byte `branch_j` storage,
  and uniform-exponent Fermat inversion (`p - 2`) with zero simdgroup divergence:
  - `rhonet_walk_kernel_4x32`: odd prime `p < 2^127`, `n < 2^128` (4×32-bit CIOS; toy curves, **Exercise 97**, **ECCp-109**)
  - `rhonet_walk_kernel_5x28`: odd prime `p < 2^136`, `n < 2^136` (5×28-bit deferred-carry branchless Montgomery `R = 2^140` + `mont_sqr28` + constant-time Bernstein-Yang `divsteps28` inversion; **131-bit / ECCp-131**)
- **`fast_walker.py`** — Python `ctypes` wrappers (`NativeCpuWalker`, `NativeMetalWalker`)
  with the same checkpoint/opening interface as `rhonet.ec.BatchWalker`.

## Constraints

- Plain `r`-adding walk (`negation_map = false`), `1 <= w <= 63`, `1 <= v <= 63`.
- C backend: `p < 2^127`, `n < 2^128`.
- Metal backend: auto-selects 4×32-bit (`p < 2^127, n < 2^128`) or 5×28-bit (`p < 2^136, n < 2^136`, including ECCp-131), `r <= 256`.

## Build, Validate & Benchmark

```bash
make -C native
.venv/bin/python tests/test_native.py -v
.venv/bin/python native/bench_and_validate.py
```

Measured on Apple M6:

| Challenge & Backend | Throughput | Ratio vs. 1-core Python |
|---|---|---|
| ECCp-97: Python `BatchWalker` (1 core, `B=64`, end-to-end) | 0.83 M steps/s | 1.0× |
| ECCp-97: C 2-limb Montgomery (1 core, `B=128`, end-to-end) | 31.85 M steps/s | 38.6× |
| ECCp-97: C 2-limb Montgomery (12 cores, raw kernel) | 201.24 M steps/s | 243.6× (raw vs. 1c Py) |
| ECCp-97: Metal 4×32-bit AoSoA32 (`8192t × B=32`, raw kernel) | **753.97 M steps/s** | **~908×** (raw vs. 1c Py) |
| 131-bit (`Curve131Fixture`): Python `BatchWalker` (1 core, `B=64`, end-to-end) | 0.46 M steps/s | 1.0× |
| 131-bit (`Curve131Fixture`): Metal 5×28-bit + `divsteps28` + `mont_sqr28` (`16384t × B=16`, raw kernel) | **924.56 M steps/s** | **~2,010×** (raw vs. 1c Py) |

Note: the 12-core C and Metal GPU rows measure raw kernel stepping (without per-dispatch DP replacement or checkpoint hashing, which occur once per `2^20`–`2^32` steps). During a bulk `step(k)` call (`k > 1`), any slot that finishes mid-dispatch stays idle until the next internal dispatch boundary refills it.
