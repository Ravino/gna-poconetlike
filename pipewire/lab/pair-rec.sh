#!/bin/bash
# Training-data recorder (local files only): the raw Scarlett mic and the raw headset mic at the same time, FLAC, 10-minute segments in data/pairs/.
# Total size is capped (default 2.5 GB, oldest segments are deleted). Start: systemctl --user start pair-rec   Stop: systemctl --user stop pair-rec
D="$(cd "$(dirname "$0")/../.." && pwd)/data/pairs"; CAP_MB=${CAP_MB:-2500}; mkdir -p "$D"
SC=$(pactl list short sources | awk '/Focusrite_Scarlett.*Mic1__source/{print $2; exit}')
HS=alsa_input.usb-Logitech_PRO_X_Wireless_Gaming_Headset-00.mono-fallback
T=$(date +%Y%m%d-%H%M%S)
rec(){ pw-record --raw --target "$1" --format s16 --rate 48000 --channels 1 - 2>/dev/null | ffmpeg -v error -y -f s16le -ar 48000 -ac 1 -i - -c:a flac -f segment -segment_time 600 -reset_timestamps 1 "$D/${2}_${T}_%03d.flac"; }
rec $SC scarlett & rec $HS headset &
( while true; do sleep 60; while [ $(du -sm "$D" | cut -f1) -gt $CAP_MB ]; do f=$(ls -tr "$D"/*.flac 2>/dev/null | head -1); [ -n "$f" ] && rm -f "$f" || break; done; done ) &
# if a recorder dies (PipeWire restart, device gone) leave with an error so systemd restarts the whole service
wait -n; echo "pair-rec: a recorder exited, restarting" >&2; kill $(jobs -p) 2>/dev/null; exit 1
