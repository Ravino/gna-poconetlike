# Summary of results (Arrow Lake GNA 3.5, kernel 7.3.4, libgna v1.1.0)

| Item | Result |
|---|---|
| Intel noise-suppression-poconetlike-0001, convolutions on GNA | 55 of 56 (STFT 1x256 stride 128 stays on CPU); 36-75 dB per layer (16-bit) |
| Whole network, hybrid (speaker 84 / 7850, noise 5 dB) | output SNR vs float 53.7 / 56.9 dB (per-layer scales), 57.5 / 61.2 dB (per-channel scales); SI-SDR vs clean 16.6 dB, identical to float |
| Frame time (128 ms budget) | float model on CPU 12-13 ms; hybrid 64-68 ms = CPU segments 15 ms + GNA 43-51 ms |
| Real-time energy over idle (RAPL, 1 frame / 128 ms) | float CPU 0.72-0.85 J/frame; hybrid 0.16-0.54 J/frame (1.5-4.5x lower) |
| CPU part breakdown | 1.2 ms operator time + ~13 ms call overhead (56 infer() calls) |
| Layer chaining | <= ~5 ms/frame potential (fixed ~90 us per request) |
| Fused bias + LeakyReLU | works on hardware (patch now in the gna repository), little gain: activation sits after Concat |
| RNNoise | stays on CPU: GRU gating cannot run on GNA, ~1% of one core already |
| Open questions | faster uArch params / int8 (open), C++ pipeline without Python, PipeWire filter |
