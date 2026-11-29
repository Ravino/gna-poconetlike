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

## PipeWire filter (`src/nsfilter.cpp`)

Mono filter node `gna-denoise` (input/output ports, 32-bit float). It decimates the graph rate (48 kHz by default) to the
model's 16 kHz, runs 2048-sample frames on a worker thread (CPU segments + GNA), and interpolates back. The realtime
callback only resamples and moves samples through lock-free rings. Latency: about 240 ms cushion (configurable,
`--latency-ms`) plus the model's own 40 ms.

Build needs the PipeWire headers (`libpipewire-0.3-dev`, `libspa-0.2-dev`); they can be unpacked from the .deb into a
scratch directory with `dpkg -x` instead of installing. With `$PW` pointing at the unpacked `usr/include`:

    g++ -O3 -march=native -std=c++17 src/nsfilter.cpp -I$OV/include -I/usr/local/include/gna \
        -I$PW/pipewire-0.3 -I$PW/spa-0.2 -L$OV/libs -l:libopenvino.so.2641 -L/usr/local/lib -lgna \
        -l:libpipewire-0.3.so.0 -lpthread -Wl,-rpath,$OV/libs -Wl,-rpath,/usr/local/lib -o build/nsfilter

Run from `work/` (the bundle comes from `py/export_bundle.py`):

    ../build/nsfilter --bundle ../build/bundle [--rate 48000] [--threads N] [--name NAME] [--target NODE]

Without `--target` the node is not linked automatically; link it with `pw-link` or WirePlumber rules. An unconnected
input is treated as silence. Offline check without PipeWire: `--file in48.f32 out48.f32` (output lags the input by
2048 samples of pipeline fill plus the model delay). Measured: live pass-through of speech works, no underruns or overruns;
offline SI-SDR against clean speech 15.37 dB versus 15.49 dB for the 16 kHz tool (difference is the 3:1 resampler).
A pure tone is suppressed by the model as non-speech, so use speech to test.

Makeup gain and idle: the network lowers speech by about 8-10 dB (same in the float model), so nsfilter applies a slow AGC
after it (`--agc-target-db -30`, `--max-gain-db 15`, soft limiter at 0.8..1.0, `--no-agc` to disable). On 60 s of real
speech it adds +7.2 dB on speech windows. Frames of digital silence skip the network. Default cushion is now 320 ms
(`--latency-ms`), up from 240 ms, to ride out CPU scheduling spikes.

Dry path: the network also removes quiet speech, so nsfilter adds the original signal back at `--dry-db` (default -12 dB),
aligned by the model delay. On a 5-minute recording this cut the loss on quiet windows from -15 dB to -8 dB and on the
loudest (transient) windows from -53 dB to -12 dB. `--dry-db -100` turns it off. Pre-gain on the input did not change what
the model keeps (checked with +6/+12/+18 dB), so there is none.

Update after listening tests: the first variant (no AGC, no dry mix) sounded better and had no overload, so both are now
off by default and enabled with `--agc` and `--dry-db N`.

## Permanent setup (user systemd units)

`systemd/` holds four units, copied to `~/.config/systemd/user/` and enabled: `gna-denoise-headset`, `gna-denoise-laptop`
(run `scripts/nsmic.sh`: one nsfilter plus a loop that keeps the microphone and the virtual-microphone links in place, also
after unplug/replug) and `gna-mic-headset`, `gna-mic-laptop` (`pw-loopback` that exposes the filter output as a normal
`Audio/Source`). Applications now see two extra microphones: "Headset microphone (GNA denoise)" (`gna_mic_headset`) and
"Laptop microphone (GNA denoise)" (`gna_mic_laptop`). The system default source is not changed. Scarlett is not wired yet.
Reinstall: `cp systemd/*.service ~/.config/systemd/user/ && systemctl --user daemon-reload`.
Both instances share the one GNA; frames of digital silence are skipped.

Restore stage (`--air-db`, `--low-shelf-db`): the model works at 16 kHz, so its output has nothing above 8 kHz and about
6-8 dB less low end than RNNoise-based chains (measured on Scarlett recordings: 8-20 kHz at -45 dB, 50-200 Hz at -4 dB versus
+3 dB). `--air-db G` brings back the band above 8 kHz from the aligned input (4th-order high-pass, gated by the denoised
signal), `--low-shelf-db G` adds a low shelf at 250 Hz. With `--air-db -2 --low-shelf-db 6` the offline spectrum on a Scarlett
recording is within 5 dB of the unprocessed one everywhere. Both are off by default.

Scarlett (fixed setup, chosen by ear): `systemd/gna-denoise-scarlett.service` runs `scripts/nsscarlett.sh --air-db -2 --low-shelf-db 6`:
Scarlett input 1 -> GNA model (with restored highs and lows) -> the existing "Scarlett Input 1 (Studio)" chain, whose RNNoise stage
is kept in bypass (`rnn:Dry Mix` 1.0, re-applied by the script, no edit of the chain config). To go back to RNNoise:
`systemctl --user disable --now gna-denoise-scarlett`, then restart pipewire (or set `rnn:Dry Mix` to 0.12 and relink the mic).

Room-reverb suppression (`--dereverb RT60 --dereverb-over X`): spectral subtraction of the late tail with an exponential decay
model, 512-point STFT at 16 kHz on the model output (adds 24 ms). On 41 s of speech convolved with a synthetic RIR (RT60 0.5 s)
it raised SI-SDR against the clean speech by only 0.6-0.9 dB over the model alone (0.7 dB -> 1.3-1.6 dB); the model itself
lowers SI-SDR on reverberant input (3.7 -> 0.7 dB). Judge by ear: `scripts/scarlett_mode.sh dereverb|fixed|monitor on|off`.

Final Scarlett setup: the chain config `70-scarlett-input1-studio.conf` no longer contains RNNoise (original saved in
`~/.config/pipewire/backup/`), presence +2.5 dB at 3.2 kHz and air +3 dB, chosen by ear; the GNA service feeds it. If the service is
down, WirePlumber links the raw microphone to the chain. `scripts/nsscarlett.sh` only keeps the links; test feed from another mic:
`scripts/scarlett_mode.sh source headset` (and `source scarlett` to go back), `monitor on|off` for the headphones.
