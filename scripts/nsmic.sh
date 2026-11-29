#!/bin/bash
# Run one nsfilter instance and keep a microphone linked to its input (survives unplug/replug).
# usage: nsmic.sh NAME SOURCE_NODE SOURCE_PORT [nsfilter options...]
NAME=$1; SRC=$2; PORT=$3; shift 3
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R/work" || exit 1
"$R/build/nsfilter" --bundle "$R/build/bundle" --name "gna-denoise-$NAME" "$@" &
NF=$!; trap 'kill $NF 2>/dev/null; wait $NF; exit 0' TERM INT
while kill -0 $NF 2>/dev/null; do
  if ! pw-link -l 2>/dev/null | grep -A1 "^gna-denoise-$NAME:input" | grep -q "$SRC:$PORT"; then
    pw-link "$SRC:$PORT" "gna-denoise-$NAME:input" 2>/dev/null
  fi
  for ch in FL FR; do # the virtual microphone (pw-loopback capture side, see systemd/gna-mic-*.service)
    if pw-link -i 2>/dev/null | grep -q "^gna-mic-$NAME-in:input_$ch" && ! pw-link -l 2>/dev/null | grep -A1 "^gna-denoise-$NAME:output" | grep -q "gna-mic-$NAME-in:input_$ch"; then
      pw-link "gna-denoise-$NAME:output" "gna-mic-$NAME-in:input_$ch" 2>/dev/null
    fi
  done
  sleep 2
done
wait $NF
