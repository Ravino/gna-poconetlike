#!/bin/bash
# Switch the Scarlett GNA setup between the fixed service and a test variant with room-reverb suppression.
#   scarlett_mode.sh fixed        - gna-denoise-scarlett.service as installed
#   scarlett_mode.sh dereverb [RT60] [OVER]   - same plus --dereverb RT60 (default 0.5 s) --dereverb-over OVER (default 1.5)
#   scarlett_mode.sh monitor on|off - hear the chain output in the headset headphones (about 360 ms late)
R=$(cd "$(dirname "$0")/.." && pwd); O=alsa_output.usb-Logitech_PRO_X_Wireless_Gaming_Headset-00.analog-stereo
case $1 in
  fixed) systemctl --user stop gna-denoise-scarlett-test 2>/dev/null; systemctl --user reset-failed 2>/dev/null; systemctl --user start gna-denoise-scarlett;;
  dereverb) systemctl --user stop gna-denoise-scarlett gna-denoise-scarlett-test 2>/dev/null; systemctl --user reset-failed 2>/dev/null
    systemd-run --user --quiet --unit=gna-denoise-scarlett-test "$R/scripts/nsscarlett.sh" --air-db -2 --low-shelf-db 6 --dereverb "${2:-0.5}" --dereverb-over "${3:-1.5}";;
  monitor) if [ "$2" = on ]; then pw-link scarlett_in1_studio:capture_MONO $O:playback_FL; pw-link scarlett_in1_studio:capture_MONO $O:playback_FR; else pw-link -d scarlett_in1_studio:capture_MONO $O:playback_FL; pw-link -d scarlett_in1_studio:capture_MONO $O:playback_FR; fi;;
  *) echo "usage: $0 fixed|dereverb [RT60] [OVER]|monitor on|off"; exit 1;;
esac
