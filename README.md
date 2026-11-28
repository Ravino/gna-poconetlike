# nsport

Port of the Intel noise-suppression-poconetlike-0001 convolution layers to a GNA 3.5 accelerator.

- `src/` - C++ probes and benchmarks built on the Gna2 API
- `py/` - layer capture, quantization, accuracy and power measurement scripts

Build a probe: `g++ -O1 src/gna_conv.cpp -I/usr/local/include/gna -L/usr/local/lib -lgna -o gna_conv`
