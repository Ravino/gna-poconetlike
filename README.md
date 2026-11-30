# nsport

Port of the Intel noise-suppression-poconetlike-0001 convolution layers to an Intel GNA 3.5 accelerator
(Arrow Lake, kernel driver `gna` + libgna from the `gna35` repository, expected next to this one or via `GNA35=`).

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

## Install as a user service (PipeWire microphones)
```
scripts/install.sh      # renders systemd units, PipeWire chains and env files from the templates (@NSPORT@, @HOME@, @SCARLETT_SERIAL@)
systemctl --user daemon-reload && systemctl --user restart pipewire
systemctl --user enable --now gna-mic@scarlett gna-mic@headset gna-mic@laptop speech-volume-sync nsport-health.timer
```
`install.sh` autodetects the Focusrite serial (`SCARLETT_SERIAL=...` to force it); edit `CAPTURE` in `~/.config/nsport/*.env` for other microphones.
The RNNoise LADSPA plugin path in the Scarlett chain is `~/.local/lib/ladspa/librnnoise_ladspa.so` (the node is bypassed by default).
Dry run into a scratch directory: `DEST_SYSTEMD=/tmp/x/sd DEST_PW=/tmp/x/pw DEST_ENV=/tmp/x/env scripts/install.sh`.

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

## PipeWire integration (`src/nsfilter.cpp`)

`nsfilter` is one process per microphone. A capture stream records the microphone node (WirePlumber keeps it linked, also after
unplug) and a playback stream publishes the result as a normal `Audio/Source`. It decimates the graph rate (48 kHz) to the model's
16 kHz, runs 2048-sample frames on a worker thread (CPU segments plus GNA) and interpolates back; the realtime callbacks only resample
and move samples through lock-free rings. When nobody reads the virtual microphone for 1.5 s the worker stops computing, so the GNA
and the CPU are only used for microphones that are in use. Latency is about 390 ms (320 ms cushion that covers the 128 ms frame and
about 60 ms of compute, 40 ms model delay, 24 ms reverb suppression); `--latency-ms` changes the cushion.

Build needs `libpipewire-0.3-dev` and `libspa-0.2-dev` (installed), with `$OV` the openvino directory of the venv:

    g++ -O3 -march=native -std=c++17 src/nsfilter.cpp -I$OV/include -I/usr/local/include/gna $(pkg-config --cflags libpipewire-0.3) \
        -L$OV/libs -l:libopenvino.so.2641 -L/usr/local/lib -lgna $(pkg-config --libs libpipewire-0.3) -lpthread \
        -Wl,-rpath,$OV/libs -Wl,-rpath,/usr/local/lib -o build/nsfilter

Options: `--bundle DIR --capture NODE --source NAME [--description TEXT] [--rate 48000] [--threads N] [--latency-ms 320]`
and the processing stages below. Offline test without PipeWire: `--file in48.f32 out48.f32` (output lags the input by the pipeline fill
plus the model delay). A pure tone is suppressed by the model as non-speech; test with speech.

Processing stages (all measured on real recordings, chosen by ear):
- Restore stage: the model works at 16 kHz, so its output has nothing above 8 kHz and about 6-8 dB less low end than RNNoise chains.
  `--air-db G` brings the band above 8 kHz back from the aligned input (gated by the denoised signal), `--low-shelf-db G` adds a low
  shelf at 250 Hz. With `--air-db -2 --low-shelf-db 6` the spectrum stays within about 5 dB of the unprocessed one everywhere.
- Room-reverb suppression `--dereverb RT60 --dereverb-over X`: spectral subtraction of the late tail with an exponential decay model
  (512-point STFT at 16 kHz). On speech with a synthetic RIR (RT60 0.5 s) it gains only 0.6-0.9 dB SI-SDR, the audible effect was
  judged good by listening.
- Keyboard clicks `--declick DB` (12 works): a short burst far above both neighbours (20-80 ms away) is pulled down to the neighbour level;
  speech always has loud neighbours. Input leveller `--pre-agc TARGET_DB` (e.g. -30, up to +15 dB) lifts a quiet voice before the model
  when stepping away from the microphone, but it also lifts the surroundings. Both are implemented, tested and OFF in the final
  preset (listening: words came out ragged).
- RT priority: `--rt 10` asks RTKit (DBus, no limits.d change) for nice -15 on the process and SCHED_FIFO 10 on the worker; under 24 busy loops underruns dropped from 566 to 17 in 25 s. Latency cushion: keep `--latency-ms 320`. With 250 the aligned band above 8 kHz is gated out (8-12 kHz fell from -10 dB to -56 dB).
- Off by default and not used: `--agc` (slow makeup gain towards -30 dBFS, soft limiter) and `--dry-db N` (parallel dry mix);
  both sounded overloaded in listening tests.

Final Scarlett preset (chosen by ear 2026-11-29): `--air-db -2 --low-shelf-db 6 --dereverb 0.5 --dereverb-over 1.5`, latency 320 ms,
studio chain with presence +3 dB at 3.2 kHz and velvet +1.5 dB at 250 Hz; a parallel "density" stage sounded cottony on Scarlett and
was removed (it stays in the headset chain). Microphone names: `Scarlett/Headset/Laptop - Studio (GNA)` and `... - Denoise only (GNA)`.

### Final preset (user-approved, 2026-11-29)
`pipewire/70-scarlett-input1-studio.conf`, `71-studio-headset.conf`, `72-studio-laptop.conf` and `systemd/env/*.env` are the approved state
identical to what runs live. Scarlett chain: HPF 80, RNNoise bypass, gate, warm shelf 150 Hz +5.5, deep peak 105 Hz +5.5,
mud -4.5 @350, presence +2.5 @4k, de-ess -1.5 @6.8k, valve, expander, leveler, compressor, air shelf 10k +3.5, limiter; `--rt 10` on all mics.
Headset/laptop are generated from it by `scripts/gen_studio_chains.sh`. Install: copy 70/71/72 to `~/.config/pipewire/pipewire.conf.d/`, env files
to `~/.config/nsport/`, restart pipewire, then `gna-mic@scarlett/headset/laptop` and re-link the monitor. Change one thing at a time with a backup.
Rejected (no gain): exciter, bass-band compressor, stronger leveller, sidechain gate, multiband.

### Permanent setup (user systemd units and PipeWire config)

- `systemd/gna-mic@.service` is a template; instance `NAME` reads `~/.config/nsport/NAME.env` (copies in `systemd/env/`): `CAPTURE`
  (microphone node), `SOURCE` (virtual microphone node name), `DESC` and `OPTS`. Instances: `headset`, `laptop`, `scarlett`
  (`gna_mic_headset`, `gna_mic_laptop`, `gna_mic_scarlett`). Reinstall:
  `cp systemd/env/*.env ~/.config/nsport/; cp systemd/gna-mic@.service ~/.config/systemd/user/; systemctl --user daemon-reload`.
- Studio chains (filter-chain configs in `~/.config/pipewire/pipewire.conf.d/`): `70-scarlett-input1-studio.conf` is the master preset
  (HPF 80 Hz, gate, warm +4.5 dB at 150 Hz, mud -3.5 dB at 350 Hz, presence +2.5 dB at 3.2 kHz, de-ess -4 dB at 6.8 kHz, valve, expander,
  leveler, compressor, air +3 dB at 10 kHz, limiter) and reads `gna_mic_scarlett`. `scripts/gen_studio_chains.sh` generates
  `71-studio-headset.conf` and `72-studio-laptop.conf` from it, reading `gna_mic_headset` and `gna_mic_laptop`. After a preset change
  run the script and restart pipewire. The original RNNoise version of the master chain is saved in `~/.config/pipewire/backup/`.
- The headset chain additionally has parallel compression (`dens`, ratio 6, 40 % wet) for body; `gen_studio_chains.sh` adds it. A copy of the master preset is in `pipewire/` for versioning.
- Nodes seen by applications: "Scarlett Input 1 (Studio)", "Headset (Studio)", "Laptop (Studio)" and the plain GNA microphones.
  The system default source is not changed.
- Test: feed another microphone into a chain by editing `CAPTURE` in `~/.config/nsport/NAME.env` and
  `systemctl --user restart gna-mic@NAME`. To hear a chain in the headphones:
  `pw-link scarlett_in1_studio:capture_MONO alsa_output.usb-Logitech_PRO_X_Wireless_Gaming_Headset-00.analog-stereo:playback_FL` (and `_FR`).
- Switch off: `systemctl --user disable --now gna-mic@headset gna-mic@laptop gna-mic@scarlett`.
