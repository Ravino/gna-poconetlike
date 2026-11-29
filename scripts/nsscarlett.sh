#!/bin/bash
# Scarlett input 1 -> GNA noise suppression -> existing "Scarlett Input 1 (Studio)" filter chain (70-scarlett-input1-studio.conf).
# Keeps the links in place and the chain's RNNoise stage in bypass (Dry Mix 1.0), so only the GNA model denoises.
# usage: nsscarlett.sh [nsfilter options...]
M=alsa_input.usb-Focusrite_Scarlett_2i2_USB_@SCARLETT_SERIAL@-00.HiFi__Mic1__source
CH=scarlett_in1_studio_capture
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R/work" || exit 1
"$R/build/nsfilter" --bundle "$R/build/bundle" --name gna-denoise-scarlett "$@" &
NF=$!; trap 'kill $NF 2>/dev/null; wait $NF; exit 0' TERM INT
linked(){ pw-link -l 2>/dev/null | grep -A3 "^$1" | grep -q -- "$2"; }
n=0
while kill -0 $NF 2>/dev/null; do
  linked "gna-denoise-scarlett:input" "$M:capture_MONO" || pw-link "$M:capture_MONO" gna-denoise-scarlett:input 2>/dev/null
  if pw-link -i 2>/dev/null | grep -q "^$CH:input_MONO"; then
    linked "$CH:input_MONO" "gna-denoise-scarlett:output" || pw-link gna-denoise-scarlett:output "$CH:input_MONO" 2>/dev/null
    linked "$CH:input_MONO" "$M:capture_MONO" && pw-link -d "$M:capture_MONO" "$CH:input_MONO" 2>/dev/null
    if (( n % 5 == 0 )); then
      id=$(pw-cli ls Node 2>/dev/null | awk '/^\tid /{id=$2} /node.name = "'$CH'"/{print id}' | tr -d ,)
      [ -n "$id" ] && pw-cli s "$id" Props '{ params = [ "rnn:Dry Mix" 1.0 ] }' >/dev/null 2>&1
    fi
  fi
  n=$((n+1)); sleep 2
done
wait $NF
