#!/bin/bash
# Live test: headset mic -> gna-denoise -> headset headphones, recording raw and processed audio to data/live/<time>/.
# Stop with scripts/live_stop.sh. Run from anywhere.
set -e
systemctl --user reset-failed 2>/dev/null || true
R=$(cd "$(dirname "$0")/.." && pwd); T=$(date +%Y%m%d-%H%M%S); D=$R/data/live/$T; mkdir -p "$D"; echo "$D" > "$R/data/live/current"
H=alsa_input.usb-Logitech_PRO_X_Wireless_Gaming_Headset-00.mono-fallback
O=alsa_output.usb-Logitech_PRO_X_Wireless_Gaming_Headset-00.analog-stereo
systemd-run --user --quiet --unit=nsfilter --working-directory="$R/work" --property=StandardOutput=file:$D/nsfilter.log --property=StandardError=file:$D/nsfilter.log "$R/build/nsfilter" --bundle "$R/build/bundle"
for i in $(seq 40); do pw-link -i | grep -q '^gna-denoise:input' && break; sleep 0.5; done
pw-link $H:capture_MONO gna-denoise:input
pw-link gna-denoise:output $O:playback_FL
pw-link gna-denoise:output $O:playback_FR
systemd-run --user --quiet --unit=nsrec-raw-$T pw-record --target "$H" --rate 48000 --channels 1 --format s16 "$D/raw.wav"
systemd-run --user --quiet --unit=nsrec-out-$T pw-record -P '{ node.name=nsrec-out node.autoconnect=false }' --rate 48000 --channels 1 --format s16 "$D/denoised.wav"
for i in $(seq 20); do pw-link -i | grep -q '^nsrec-out:input' && break; sleep 0.3; done
pw-link gna-denoise:output nsrec-out:input_MONO
echo "running, data in $D"
