#!/bin/bash
# Scarlett input 1 -> GNA noise suppression -> existing "Scarlett Input 1 (Studio)" filter chain (70-scarlett-input1-studio.conf).
# Keeps the links in place. Test mode: write "NODE PORT" into $XDG_RUNTIME_DIR/nsscarlett-source to feed another microphone instead (delete the file to go back).
# usage: nsscarlett.sh [nsfilter options...]
M=alsa_input.usb-Focusrite_Scarlett_2i2_USB_@SCARLETT_SERIAL@-00.HiFi__Mic1__source
CH=scarlett_in1_studio_capture
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R/work" || exit 1
"$R/build/nsfilter" --bundle "$R/build/bundle" --name gna-denoise-scarlett "$@" &
NF=$!; trap 'kill $NF 2>/dev/null; wait $NF; exit 0' TERM INT
SRCFILE=${XDG_RUNTIME_DIR:-/tmp}/nsscarlett-source
linked(){ pw-link -l 2>/dev/null | grep -A3 "^$1" | grep -q -- "$2"; }
while kill -0 $NF 2>/dev/null; do
  SRC=$M PORT=capture_MONO; [ -s "$SRCFILE" ] && read -r SRC PORT < "$SRCFILE"
  # drop microphones that are not the wanted source
  for old in $(pw-link -l 2>/dev/null | awk '/^gna-denoise-scarlett:input/{f=1;next} /^[^ ]/{f=0} f&&/\|<-/{print $2}'); do [ "$old" != "$SRC:$PORT" ] && pw-link -d "$old" gna-denoise-scarlett:input 2>/dev/null; done
  linked "gna-denoise-scarlett:input" "$SRC:$PORT" || pw-link "$SRC:$PORT" gna-denoise-scarlett:input 2>/dev/null
  if pw-link -i 2>/dev/null | grep -q "^$CH:input_MONO"; then
    linked "$CH:input_MONO" "gna-denoise-scarlett:output" || pw-link gna-denoise-scarlett:output "$CH:input_MONO" 2>/dev/null
    linked "$CH:input_MONO" "$M:capture_MONO" && pw-link -d "$M:capture_MONO" "$CH:input_MONO" 2>/dev/null
  fi
  sleep 2
done
wait $NF
