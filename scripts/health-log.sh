#!/bin/bash
# Append one health line per run: GNA services, underruns in the last 30 min, load, RT on the Scarlett worker, volume sync.
L=$HOME/.local/state/nsport-health.log; mkdir -p "$(dirname "$L")"
u=""; for m in scarlett headset laptop; do st=$(systemctl --user is-active gna-mic@$m); n=$(journalctl --user -u gna-mic@$m --since '-30min' --no-pager 2>/dev/null | grep -c 'underruns'); last=$(journalctl --user -u gna-mic@$m --since '-30min' --no-pager 2>/dev/null | grep 'underruns' | tail -1 | sed -E 's/.*underruns ([0-9]+) overruns ([0-9]+).*/u=\1 o=\2/'); u="$u $m:$st events=$n ${last:+($last)}"; done
pid=$(pgrep -f 'build/nsfilter.*scarlett' | head -1); rt=$(ps -o ni= -p "$pid" 2>/dev/null | tr -d ' ')
air=$(journalctl --user -u "gna-mic@*" --since '-30min' --no-pager 2>/dev/null | grep -c 'air alignment lost')
rss=$(ps -o rss= -C nsfilter | awk '{printf "%d ",$1/1024}')
echo "$(date '+%F %T') load=$(cut -d' ' -f1 /proc/loadavg) nice=${rt:-none} sync=$(systemctl --user is-active speech-volume-sync) rssMB=${rss% } air_lost=$air |$u" >> "$L"
