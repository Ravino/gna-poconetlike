# nsport

Port of the Intel noise-suppression-poconetlike-0001 convolution layers to an Intel GNA 3.5 accelerator
(Arrow Lake, kernel driver `gna` + libgna from @GNA35@).

## Layout
- `src/` - C++: `gnahost` (C API over Gna2 for Python), probes `gna_conv`, `gna_bench`, `gna_chain`, `gna_conv_act`
- `py/` - layer capture, quantization, accuracy, power and the hybrid CPU/GNA run
- `patches/` - libgna CNN2D activation-segments fix (kept out of gna35 on purpose)
- `scripts/` - `fetch_model.sh`, `fetch_speech.py`, `build_libgna_act.sh`
- `docs/` - measurements (`results.md`, `all_convs.txt`, `hybrid.txt`)
- `build/`, `data/`, `work/` - not tracked (build outputs, model + speech, symlinked working dir)

## Setup after a fresh checkout / reboot
```
make                                  # build/libgnahost.so + probes
scripts/fetch_model.sh                # data/model/m.xml, m.bin   (PROXY=socks5h://127.0.0.1:1080 if needed)
python3 scripts/fetch_speech.py       # data/speech/s_*.f32       (needs ffmpeg)
scripts/build_libgna_act.sh           # build/libgna-act (libgna + activation-segments patch)
ln -sf ../data/model/m.xml work/m.xml; ln -sf ../data/model/m.bin work/m.bin; ln -sf ../build/gna_conv_act work/gna_conv_act
```

## C++ runtime (no Python at run time)
```
python ../py/export_bundle.py ../build/bundle ../data/speech/s_5895.f32,../data/speech/s_5694.f32,../data/speech/s_3000.f32   # from work/
../build/nspipe hybrid ../build/bundle in.f32 out.f32 [threads] [paced_seconds]
../build/nspipe float m.xml in.f32 out.f32 [threads] [paced_seconds]
python ../py/power_nspipe.py 15 4      # RAPL power, real-time pacing
```
Build: `OV=~/venvs/openvino-npu/lib/python3.12/site-packages/openvino; g++ -O3 -march=native -std=c++17 src/nspipe.cpp -I$OV/include -I/usr/local/include/gna -L$OV/libs -l:libopenvino.so.2641 -L/usr/local/lib -lgna -Wl,-rpath,$OV/libs -Wl,-rpath,/usr/local/lib -o build/nspipe`

## Runs (from `work/`)
```
GNA_LIB=$PWD/../build/libgna-act python ../py/all_convs.py ../data/speech/s_84.f32            # every conv on GNA, int16, SNR + time
GNA_LIB=$PWD/../build/libgna-act python ../py/stream_layers_act.py ../data/speech/s_84.f32     # fused bias + leaky ReLU on 8 layers
python ../py/hybrid_run.py ../data/speech/s_84.f32 ../data/speech/s_5895.f32 16                 # whole network, 55 convs on GNA
```
`python` = the OpenVINO venv (`~/venvs/openvino-npu/bin/python -I`).
