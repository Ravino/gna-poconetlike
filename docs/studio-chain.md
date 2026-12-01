# Studio voice chain: neural denoise, VAD gate, high-band student, studio EQ

Signal path (one process reads each microphone, everything else is a PipeWire graph):

    microphone -> gna-mic@NAME (nsfilter: GNA denoise, VAD gate, dereverb, restore, optional high-band student)
               -> virtual source gna_mic_NAME -> studio filter-chain (EQ, de-esser, valve, compressor, limiter)
               -> virtual source "NAME - Studio (GNA)" -> applications / monitor loopback

## nsfilter stages added on top of the Intel model

- `--vad MODEL.onnx [--vad-thr T] [--vad-open-thr H] [--vad-hang-ms MS] [--vad-depth-db DB] [--vad-min-db DB]`
  Neural voice activity gate (Silero VAD, run by OpenVINO on the CPU, about 0.2 ms per 32 ms window; the GNA would be slower
  because of its fixed per-request cost and the recurrent layers). The decision is made on the raw input and applied to the
  output delayed by the model latency, so the gate opens before a word starts and stays open `--vad-hang-ms` after it.
  `--vad-open-thr H` is a hysteresis: a run of windows above `--vad-thr` only counts as speech if it reaches H
  (headset: 0.5, removes about 80 % of the short openings caused by chair squeaks and clicks).
  Measured on 100 s of speech with pauses: pauses -72 -> -98 dBFS, speech energy loss 0.00 dB (Scarlett).
- `--bwe DIR [--bwe-gain G] [--bwe-clip C]`
  High-band student: a small causal-ish convolution network that regenerates 8-16 kHz from the 16 kHz voice. Intended for the
  headset microphone, which has no signal above 8 kHz. Every convolution runs on the GNA (10 requests per frame).
  Output is the band as an inverted base band at 16 kHz (decimating the 8-16 kHz band without a filter folds it to 8-0 kHz),
  rebuilt at 48 kHz by interpolating, multiplying with 2cos(2*pi*16000*t), band-passing 8-16 kHz, scaling by the gain and a
  soft limit `C*tanh(x/C)` (a click must not become a piercing burst). The main path is delayed by 490 samples to match the
  160-sample look-ahead of the network.
- rtkit is D-Bus activated, so the first RT requests at boot can be refused; `--rt` now retries for 10 s.

## High-band student: model, training, GNA limits

Network (`scripts/train_bwe_v2.py`): ten Conv1d layers, symmetric padding, stride 2 three times, a 1x1 and a k=5 branch merged
by nearest upsampling, 108 k parameters, about 0.33 GMAC per second of audio. Input: voice low-passed at 7 kHz (16 kHz);
target: the 8-16 kHz band of the same recording. Loss: multi-resolution log-magnitude STFT plus the 2 ms / 8 ms envelope
of the band (without the envelope term the output has the right spectrum but impulsive peaks, +8 dBFS).
Export (`scripts/export_bwe.py`): int16 weights per filter, one input scale per layer from calibration, int32 accumulators,
dequantisation and bias on the CPU; fake-quant check against float: 5 % RMS error (SNR about 25 dB) with activations scaled to
6000 and weights to 2000 (larger scales overflow the int32 accumulator).
GNA facts verified with `scripts/gna_convk.cpp` (bit exact against numpy): 1-D convolutions work as H=1 2-D convolutions with
KW up to 9, stride 2 and a single input channel; the API has no dilation, so strides replace dilated layers.
Result on the headset recording: relative to the mids the 8-10 / 10-12 / 12-15 kHz bands go from -57 / -78 / -79 dB to
-15 / -19 / -26 dB (the same speaker on the studio microphone: -14 / -19 / -23 dB); the peak does not grow.
The trained weights are derived from a private voice recording and are not published; train your own with
`train_bwe_v2.py` and `export_bwe.py` on full-band recordings of the speaker (`scripts/fetch_vad.sh` fetches the VAD model).

## Studio chains

`pipewire/70-scarlett-input1-studio.conf`: HPF 80 Hz, chest peak +4 dB at 120 Hz, mud cut -3.5 dB at 300 Hz, presence +4 dB at 3.8 kHz (Q 1.2),
top shelf +2 dB at 4.5 kHz, de-esser (compressor with a 5-9 kHz sidechain), valve 0.38, compressor 4:1 (threshold 0.06, makeup 12), limiter 0.85.
`pipewire/71-studio-headset.conf`: HPF 80 Hz, chest +13 dB, mud -3 dB, de-esser (3.5-7 kHz), valve 0.30, compressor 2.4:1,
limiter; the missing top end comes from `--bwe`. Live tuning without a restart:
`[NODE=studio_headset_capture] pipewire/lab/lab-set.sh name:Control value` and `pipewire/lab/lab-preset.sh NAME`.
`pipewire/73-studio-monitor.conf` is a mono loopback of the studio source into the headphones.

## Reference match (2026-12-01)

The Scarlett chain was tuned against a reference voice recording: 1/3-octave levels relative to 0.5-2 kHz match within 3 dB from 125 Hz to
12 kHz (8-12 kHz: -12.4 dB against -13.5 dB, 12-16 kHz: -19.2 dB against -19.6 dB). Method: the repeated phrase was recorded, the studio chain
was emulated offline with the same LSP/swh plugins through ffmpeg (it reproduced the live output within 1 dB) and the EQ was fitted by coordinate
descent against the reference spectrum. Findings that mattered:

- The air band (raw above 8 kHz) was lost whenever the model path dropped input frames while catching up (the output and the raw copy drifted apart,
  `air alignment lost`); nsfilter now counts the dropped samples (`in_skip`) and keeps the alignment.
- Noise in the pauses came from the studio compressor makeup lifting the residue of the VAD gate; the gate depth is -45 dB and `--vad-open-thr 0.5` ignores short
  low-probability noises. Pause floor: -105 dBFS median.
- Input level: at the maximum of the interface gain the input clips (up to 13 % of the samples), which sounds like crackle; the usable position gives about
  -21 dBFS speech RMS with peaks near -4.5 dBFS. Higher input level also makes the model remove more noise.
- Speech level of the reference (-10.7 dBFS RMS, crest 10.7 dB) cannot be matched by the chain without lifting the noise between words (+12-15 dB); the compressor
  makeup (12) raises speech by about 4.6 dB, the limiter ceiling stays at 0.85.

## Diagnostics and data

- `pipewire/lab/lab-tap.sh`: rolling 2-minute recordings of the raw microphone, the GNA output, the studio output and the
  headphone output (use it to see at which stage a dropout happens).
- `pipewire/lab/pair-rec.sh`: records the raw studio and headset microphones at the same time as FLAC (size capped) to
  collect paired training data.

## Host power limit

On the development laptop the MMIO RAPL long-term limit (`/sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw`)
was found at 3 W while the MSR view showed 200 W; all cores sat near 0.4 GHz under load (a 10 M iteration Python loop took
3.95 s instead of 0.31 s) and the real-time chain broke. TLP was ruled out (its profile has no RAPL settings, it only sets EPP,
boost, ASPM, Wi-Fi). The writer is `thermald --adaptive`: it applies the firmware's DPTF tables (HONOR, `target:\_SB_.IETM.SEN1`
skin temperature trips with PL1 rows from 3 W up to 85 W, selected by OEM conditions). A test with heavy load showed PL1 falling from 85 to
30 W within seconds and coming back later. Without `--adaptive` thermald leaves the MMIO limit alone (it stayed at 85 W under the same load)
and only lowers the MSR limit gradually when the package gets hot (45 -> 41 W at 99 C). `systemd/thermald-no-adaptive.conf` is the
drop-in for `/etc/systemd/system/thermald.service.d/`. TLP keeps handling the power source (battery: EPP power, no boost).
