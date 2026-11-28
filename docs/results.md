# Measurements (Arrow Lake GNA 3.5, kernel 7.3.4)

## Findings
- CNN2D with a fused activation (PWL) was rejected by the hardware layer: the uArch parameter call always passed zero activation segments. Passing the real segment count (patches/libgna-cnn2d-activation-segments.patch) makes conv + bias + leaky ReLU with int16 output run on hardware, bit-exact against the software path.
- CNN2D output on hardware is int32 (no activation) or int16 (with activation); int8 in/out was rejected.
- All 35 PReLU layers of the model are LeakyReLU with slope 0.01, so they fit the fused PWL.

## Chained layers in one request (32->32, 3x3, 129 rows, fused leaky ReLU, int16)
| layers | us/request | us/layer | hw vs sw |
|---|---|---|---|
| 1 | 935 | 935 | identical |
| 2 | 1738 | 869 | identical |
| 4 | 3627 | 907 | identical |
| 8 | 8200 | 1025 | identical |
| 16 | 20870 | 1304 | identical |

Per-request overhead is small; layer time is compute bound (~22 GMAC/s for 129x16x32->32).

## Fused bias + leaky ReLU accuracy on real activations (speech + 5 dB noise, int16, SNR vs float)
Conv_62 73.1, Conv_93 60.2, Conv_124 52.4, Conv_2030 53.9, Conv_1754 44.5, Conv_1492 42.9, Conv_826 41.4, Conv_1230 39.8 dB.
Negative side of the PWL uses 8 segments with exact intercepts; a single far knee costs 10-20 dB.

## Energy per layer inference (RAPL package, median of 5 rounds, machine idle ~20 W)
Conv_2030: GNA 1.54 ms +3.2 W ~5.0 mJ; CPU 1 thread 0.60 ms +16.7 W ~10 mJ; CPU all cores 0.16 ms +60 W ~9.5 mJ.
Conv_1754: GNA 1.53 ms, within noise of idle; CPU 1 thread ~9.2 mJ; CPU all cores ~6.4 mJ.

## Kernel warning seen once
`drm_WARN_ON(refcount_read(&shmem->pages_use_count))` in drm_gem_shmem_release when a process exits with GEM objects still allocated (gna driver page-ref accounting). Observation only.
