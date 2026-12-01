**English** | [Русский](README.ru.md)

# gna-poconetlike: real-time noise suppression for PipeWire on the Gaussian & Neural Accelerator

A microphone filter for Linux that removes noise from your voice in real time. The neural network
[`noise-suppression-poconetlike-0001`](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/noise-suppression-poconetlike-0001)
(Intel, Open Model Zoo, Apache-2.0) runs on the Intel Gaussian & Neural Accelerator (GNA 3.5) through the
open driver and library from [gna](https://github.com/Ravino/gna). 55 of the network's 56 convolutions run on
the accelerator; the rest runs on the CPU. The result is published as an ordinary PipeWire microphone.

Tested on Debian 13, Linux `7.3.4+deb13-amd64`, Intel Arrow Lake (GNA 3.5). Other setups are untested.
See `NOTICE` for the model's origin and licence.

## How it works

`nsfilter` is one process per microphone. A capture stream records a microphone node and a playback stream
publishes the result as a normal `Audio/Source`. It decimates the graph rate (48 kHz) to the model's 16 kHz,
runs 2048-sample frames (128 ms) on a worker thread (CPU segments plus GNA) and interpolates back. The
realtime callbacks only resample and move samples through lock-free rings. When nobody reads the virtual
microphone for 1.5 s the worker stops computing, so the GNA and the CPU are used only for microphones in use.

Latency is about 390 ms: a 320 ms cushion (covers the 128 ms frame and about 60 ms of compute), 40 ms model
delay and 24 ms reverb suppression. `--latency-ms` changes the cushion.

Measured on Arrow Lake: a frame takes about 66 ms (CPU segments 15 ms, GNA 51 ms) against the 128 ms budget;
the model's output matches the float model at 53-61 dB SNR. See `docs/` for all measurements.

## Layout

- `src/` - C++: `nsfilter` (the PipeWire filter), `nspipe` (offline pipeline), `gnahost` (C API over Gna2 for Python) and probes
- `py/` - layer capture, quantization, accuracy, power and the hybrid CPU/GNA run
- `patches/` - libgna CNN2D activation-segments fix
- `scripts/` - model and speech download, installer, chain generator, health log, volume sync
- `pipewire/`, `systemd/` - filter-chain presets and user service templates
- `docs/` - measurements
- `build/`, `data/`, `work/` - not tracked (build outputs, model and speech data, working directory)

## Build

You need the open libgna from [gna](https://github.com/Ravino/gna) (expected next to this repository or via `GNA35=`),
OpenVINO (the `openvino` Python wheel provides the libraries), `libpipewire-0.3-dev`, `libspa-0.2-dev` and a C++17 compiler.

```
make                                  # build/libgnahost.so + probes
scripts/fetch_model.sh                # data/model/m.xml, m.bin  (PROXY=socks5h://host:port if needed)
python3 scripts/fetch_speech.py       # data/speech/s_*.f32      (needs ffmpeg)
scripts/build_libgna_act.sh           # build/libgna-act (libgna + activation-segments patch)
ln -sf ../data/model/m.xml work/m.xml; ln -sf ../data/model/m.bin work/m.bin; ln -sf ../build/gna_conv_act work/gna_conv_act
```

Convert the model into the GNA bundle (from `work/`, with a Python that has OpenVINO):

```
python ../py/export_bundle.py ../build/bundle ../data/speech/s_5895.f32,../data/speech/s_5694.f32,../data/speech/s_3000.f32
```

The converted bundle (`gna.bin` plus 56 segment pairs) is also attached to the releases of this repository.

Build the PipeWire filter (`OV` is the `openvino` directory of your Python environment):

```
g++ -O3 -march=native -std=c++17 src/nsfilter.cpp -I$OV/include -I/usr/local/include/gna $(pkg-config --cflags libpipewire-0.3) \
    -L$OV/libs -l:libopenvino.so.2641 -L/usr/local/lib -lgna $(pkg-config --libs libpipewire-0.3) -lpthread \
    -Wl,-rpath,$OV/libs -Wl,-rpath,/usr/local/lib -o build/nsfilter
```

Offline run without PipeWire: `build/nsfilter --bundle build/bundle --file in48.f32 out48.f32`. A pure tone is suppressed
by the model as non-speech; test with speech. Offline pipeline: build `nspipe` with the same command as `nsfilter` but `src/nspipe.cpp` and no PipeWire flags (`-o build/nspipe`), then `build/nspipe hybrid build/bundle in.f32 out.f32`.

## Install as a user service

```
scripts/install.sh      # renders systemd units, PipeWire chains and env files (@NSPORT@, @HOME@, @SCARLETT_SERIAL@)
systemctl --user daemon-reload && systemctl --user restart pipewire
systemctl --user enable --now gna-mic@scarlett gna-mic@headset gna-mic@laptop speech-volume-sync nsport-health.timer
```

- `systemd/gna-mic@.service` is a template: instance `NAME` reads `~/.config/nsport/NAME.env` with `CAPTURE`
  (microphone node), `SOURCE` (virtual microphone name), `DESC` and `OPTS`. Instances: `scarlett`, `headset`, `laptop`
  (virtual microphones `gna_mic_scarlett`, `gna_mic_headset`, `gna_mic_laptop`).
- `install.sh` autodetects the Focusrite serial (`SCARLETT_SERIAL=...` to force it). Edit `CAPTURE` for other microphones.
- Studio chains (filter-chain presets) appear as "Scarlett/Headset/Laptop - Studio (GNA)"; the plain GNA microphones are
  "... - Denoise only (GNA)". The system default source is not changed.
- After every `systemctl --user restart pipewire` also restart `gna-mic@*`.
- To hear a chain in headphones: `pw-link scarlett_in1_studio:capture_MONO <output node>:playback_FL` (and `_FR`).
- Switch off: `systemctl --user disable --now gna-mic@headset gna-mic@laptop gna-mic@scarlett`.
- Dry run into a scratch directory: `DEST_SYSTEMD=/tmp/x/sd DEST_PW=/tmp/x/pw DEST_ENV=/tmp/x/env scripts/install.sh`.

## Options

`nsfilter --bundle DIR --capture NODE --source NAME [--description TEXT] [--rate 48000] [--threads N] [--latency-ms 320]` plus
the processing stages below (all measured on real recordings and chosen by listening):

- Restore stage. The model works at 16 kHz, so its output has nothing above 8 kHz and about 6-8 dB less low end than
  RNNoise chains. `--air-db G` brings the band above 8 kHz back from the time-aligned input (gated by the denoised signal),
  `--low-shelf-db G` adds a low shelf at 250 Hz. With `--air-db -2 --low-shelf-db 6` the spectrum stays within about 5 dB
  of the unprocessed one.
- Room reverb suppression `--dereverb RT60 --dereverb-over X`: spectral subtraction of the late tail with an exponential
  decay model (512-point STFT at 16 kHz). On speech with a synthetic RIR (RT60 0.5 s) it gains 0.6-0.9 dB SI-SDR; the audible
  effect was judged good.
- RT priority `--rt 10` asks RTKit (DBus, no limits.d change) for nice -15 on the process and SCHED_FIFO 10 on the worker;
  under 24 busy loops underruns dropped from 566 to 17 in 25 s. Keep `--latency-ms 320`: with 250 the aligned band above
  8 kHz is gated out.
- Keyboard clicks `--declick DB` and an input leveller `--pre-agc TARGET_DB` are implemented and tested but off in the final
  preset (words came out ragged). `--agc` and `--dry-db N` are off by default and unused.
- Voice activity gate `--vad models/silero_vad.onnx [--vad-thr T --vad-open-thr H --vad-hang-ms MS --vad-depth-db DB]`: Silero VAD
  (`scripts/fetch_vad.sh`, OpenVINO on the CPU) decides on the raw input; the denoised output is attenuated while nobody speaks.
  The gate opens before a word starts (the output is delayed by the model latency) and holds `--vad-hang-ms` after it. Measured:
  pauses -72 -> -98 dBFS with no loss of speech energy. `--vad-open-thr` adds a hysteresis against chair squeaks and clicks.
- High-band student `--bwe DIR [--bwe-gain G --bwe-clip C]`: a small convolution network on the GNA that regenerates 8-16 kHz for
  microphones without a top end (headset). The trained weights are not published, see `docs/studio-chain.md` for the model,
  the training and the export.

## Studio presets

`pipewire/70-scarlett-input1-studio.conf`, `71-studio-headset.conf` and `72-studio-laptop.conf` with `systemd/env/*.env` are the
presets in daily use. Scarlett chain: high-pass 80 Hz, RNNoise node (bypassed), gate, warm shelf 150 Hz +5.5 dB, peak
105 Hz +5.5 dB, mud cut -4.5 dB at 350 Hz, presence +2.5 dB at 4 kHz, de-ess -1.5 dB at 6.8 kHz, valve, expander, leveller,
compressor, air shelf 10 kHz +3.5 dB, limiter; `--rt 10` on all microphones. The headset and laptop chains are generated from it by
`scripts/gen_studio_chains.sh` (the headset chain adds extra bass and presence and a parallel compressor). Tried and rejected
(no measurable gain): harmonic exciter, bass-band compressor, stronger leveller, sidechain-keyed gate, multiband.

See `docs/studio-chain.md` for the current studio chains, the live tuning tools in `pipewire/lab/` and the thermald setting that keeps the CPU power limit sane.

## Health log

`nsport-health.timer` appends one line every 30 minutes to `~/.local/state/nsport-health.log`: service state, underruns, load,
RT priority and process memory.

## Known limits

- The model passes sharp loud impulses (claps, strong knocks) and removes continuous noise. Quiet clicks are removed.
- Output above 8 kHz is rebuilt from the input, not generated by the model.
- Only the Scarlett 2i2, a Logitech headset and a laptop microphone are tested.
