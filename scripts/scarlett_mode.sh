#!/bin/bash
# Test helpers for the Scarlett GNA setup.
#   scarlett_mode.sh source headset|laptop|scarlett  - feed the GNA node and studio chain from another microphone (test only)
#   scarlett_mode.sh monitor on|off                  - hear the chain output in the headset headphones (about 360 ms late)
F=${XDG_RUNTIME_DIR:-/tmp}/nsscarlett-source; O=alsa_output.usb-Logitech_PRO_X_Wireless_Gaming_Headset-00.analog-stereo
case "$1 $2" in
  "source headset") echo "alsa_input.usb-Logitech_PRO_X_Wireless_Gaming_Headset-00.mono-fallback capture_MONO" > "$F";;
  "source laptop") echo "alsa-dsnoop-internal capture_FL" > "$F";;
  "source scarlett") rm -f "$F";;
  "monitor on") pw-link scarlett_in1_studio:capture_MONO $O:playback_FL; pw-link scarlett_in1_studio:capture_MONO $O:playback_FR;;
  "monitor off") pw-link -d scarlett_in1_studio:capture_MONO $O:playback_FL; pw-link -d scarlett_in1_studio:capture_MONO $O:playback_FR;;
  *) echo "usage: $0 source headset|laptop|scarlett | monitor on|off"; exit 1;;
esac
