#!/bin/bash
# Install nsport for the current user: render units, PipeWire chains and env files from the repo templates.
# Placeholders: @NSPORT@ = repo directory, @HOME@ = $HOME, @SCARLETT_SERIAL@ = USB serial of the Focusrite (autodetected).
# Override targets for a dry run: DEST_SYSTEMD, DEST_PW, DEST_ENV.  Needs a built build/nsfilter and build/bundle.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SD=${DEST_SYSTEMD:-$HOME/.config/systemd/user}; PW=${DEST_PW:-$HOME/.config/pipewire/pipewire.conf.d}; EV=${DEST_ENV:-$HOME/.config/nsport}
mkdir -p "$SD" "$PW" "$EV"
serial=${SCARLETT_SERIAL:-$(pw-cli ls Node 2>/dev/null | sed -nE 's/.*Focusrite_Scarlett_2i2_USB_([A-Za-z0-9]+).*/\1/p' | head -1)}
[ -n "$serial" ] || echo "note: no Focusrite found; edit CAPTURE in $EV/scarlett.env or rerun with SCARLETT_SERIAL=..." >&2
r(){ sed -e "s#@NSPORT@#$ROOT#g" -e "s#@HOME@#$HOME#g" -e "s#@SCARLETT_SERIAL@#${serial:-SERIAL}#g" "$1" > "$2"; }
for f in "$ROOT"/systemd/*.service "$ROOT"/systemd/*.timer; do r "$f" "$SD/$(basename "$f")"; done
for f in "$ROOT"/pipewire/7*.conf; do r "$f" "$PW/$(basename "$f")"; done
for f in "$ROOT"/systemd/env/*.env; do r "$f" "$EV/$(basename "$f")"; done
echo "installed into $SD, $PW, $EV"
echo "next: systemctl --user daemon-reload; systemctl --user restart pipewire; systemctl --user enable --now gna-mic@scarlett gna-mic@headset gna-mic@laptop speech-volume-sync nsport-health.timer"
