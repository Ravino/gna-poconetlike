#!/bin/bash
# usage: [NODE=studio_headset_capture] lab-set.sh name:Control value [name:Control value ...]   e.g. lab-set.sh chest:Gain 3 comp:Ratio 2
ID=$(pw-dump | python3 -I -c "
import json,sys
for o in json.load(sys.stdin):
    if o.get('info',{}).get('props',{}).get('node.name')==__import__('os').environ.get('NODE','scarlett_in1_studio_capture'): print(o['id'])")
[ -n "$ID" ] || { echo "studio chain node not found"; exit 1; }
args=""; while [ $# -ge 2 ]; do args="$args \"$1\" $2"; shift 2; done
pw-cli s "$ID" Props "{ params = [ $args ] }" >/dev/null && echo "set:$args"
