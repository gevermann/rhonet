# Native C & Apple Silicon Metal Walker Kernels

Drop-in native accelerators for `rhonet.ec.BatchWalker` implementing the exact
`rhonet-v1` `r`-adding walk (bit-identical to `rhonet/ec.py` and verified against
`spec/vectors.json` and `rounds/eccp97.json`).

## Implementations

- **`rhonet_cpu.c`** — 2-limb (`uint64_t[2]`) CIOS Montgomery arithmetic with
  Montgomery batch inversion (Binary Extended GCD) and `pthread` multi-threading.
  Builds on macOS (`librhonet_cpu.dylib`) and Linux (`librhonet_cpu.so`).
- **`rhonet_metal.metal` + `rhonet_metal.m`** — Apple Silicon Metal GPU kernel
  using 4-limb (`uint32_t[4]`) CIOS Montgomery arithmetic on native 32-bit GPU ALUs,
  coalesced strided walk memory, zero-copy unified memory (`MTLResourceStorageModeShared`),
  and uniform-exponent Fermat inversion (`p - 2`) with zero simdgroup divergence.
- **`fast_walker.py`** — Python `ctypes` wrappers (`NativeCpuWalker`, `NativeMetalWalker`)
  with the same checkpoint/opening interface as `rhonet.ec.BatchWalker`.

## Constraints

- Odd prime field `p < 2^127` and group order `n < 2^128` (covers all toy curves,
  **Exercise 97**, and **ECCp-109**; ECCp-131 will require a 3-limb / 5-limb variant).
- Plain `r`-adding walk (`negation_map = false`), `1 <= w <= 63`, `1 <= v <= 63`.

## Build, Validate & Benchmark

```bash
make -C native
.venv/bin/python tests/test_native.py
.venv/bin/python native/bench_and_validate.py
```

Measured on Apple M6 (Exercise 97, 97-bit prime):

| Backend | Throughput | Speedup vs. 1-core Python |
|---|---|---|
| Python `BatchWalker` (1 core, `B=64`) | 0.82 M steps/s | 1.0× |
| C 2-limb Montgomery (1 core, `B=128`) | 32.17 M steps/s | 39.1× |
| C 2-limb Montgomery (12 cores, `B=128/t`) | 206.28 M steps/s | 250.7× |
| Metal GPU (`4096t × B=32`, raw kernel) | 624.17 M steps/s | 758.7× |
