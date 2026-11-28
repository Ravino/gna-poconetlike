# Where the per-frame time goes (hybrid_seg.py, 128 ms frame, 55 convs on GNA)

- hybrid frame ~66 ms = CPU segments ~15 ms + GNA convs ~51 ms.
- GNA part: ~43 ms is the Gna2 request time (compute, ~12-22 GMAC/s, plus ~90 us fixed cost x 55 requests = ~5 ms); the other ~8 ms is Python quantize/copy glue.
- CPU part: OpenVINO per-op profiling (PROFILE=1) of all 56 segments shows only ~1.2 ms of real operator time per frame (Concat 0.36, Subgraph 0.35, StridedSlice 0.12, MatMul 0.12, Transpose 0.09 ms ...); the remaining ~13 ms is per-call overhead of 56 infer() calls (Python, tensor binding, thread wake-ups).
- Layer chaining (several convs per request) saves at most the ~90 us fixed cost per request (<= 5 ms per frame); measured 935 -> 869 us/layer going from 1 to 2 chained layers.
- Fusing bias/LeakyReLU into the GNA ops saves little: after each conv the graph goes Add(bias) -> Concat / residual fan-out (26 + 9 + 8 convs) or Transpose / Interpolate, and the normalisation + LeakyReLU sit after the Concat. Operator time on the CPU side is ~1 ms anyway.
- Conclusion: a C++ pipeline (no Python, one pre-bound request per segment, quantisation done once) could bring a frame to roughly GNA time + ~5 ms (~45-50 ms); further GNA gains need faster uArch settings or int8.
