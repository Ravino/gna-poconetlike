#!/bin/bash
# Rolling tap (local files only): last ~20 min of the raw mic, the GNA output, the studio chain output and what plays in the headset (headset_out monitor, stereo), 2-minute segments, s16 mono 48 kHz.
# start: systemd-run --user --unit=lab-tap /path/lab-tap.sh   stop: systemctl --user stop lab-tap
D="$(cd "$(dirname "$0")/../.." && pwd)/data/lab/tap"; mkdir -p "$D"; i=$(( $(date +%s) / 120 ))
SC=$(pactl list short sources | awk '/Focusrite_Scarlett.*Mic1__source/{print $2; exit}')
while true; do
  n=$((i % 10))
  timeout 120 pw-record --target "$SC" --format s16 --rate 48000 --channels 1 "$D/raw_$n.wav" &
  timeout 120 pw-record --target gna_mic_scarlett --format s16 --rate 48000 --channels 1 "$D/gna_$n.wav" &
  timeout 120 pw-record --target scarlett_in1_studio --format s16 --rate 48000 --channels 1 "$D/studio_$n.wav" &
  timeout 120 pw-record --target headset_out -P stream.capture.sink=true --format s16 --rate 48000 --channels 2 "$D/headphones_$n.wav" &
  wait; i=$((i+1))
done
