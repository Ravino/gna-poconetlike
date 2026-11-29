#!/usr/bin/env python3
# Keep the screen reader (speech-dispatcher) volume equal to the volume of the default "Spatial (HRTF)" sink.
# The wheel/media keys change the default sink; speech-dispatcher is routed straight to the headset (70-speech-direct.conf),
# so without this loop the wheel does not affect it. Both paths end in the same hardware sink, so equal node volume = equal loudness.
import json, subprocess, time, sys
SINK = "spatial_hrtf"
def run(*a):
    return subprocess.run(a, capture_output=True, text=True, timeout=5)
def ids():
    out = json.loads(run("pw-dump").stdout); sink = None; speech = []
    for o in out:
        p = o.get("info", {}).get("props", {})
        if o.get("type") != "PipeWire:Interface:Node": continue
        n = p.get("node.name", "")
        if n == SINK: sink = o["id"]
        elif p.get("media.class") == "Stream/Output/Audio" and n.startswith("speech-dispatcher"): speech.append(o["id"])
    return sink, speech
def vol(i):
    r = run("wpctl", "get-volume", str(i)).stdout.split()
    return (float(r[1]), "[MUTED]" in r) if len(r) >= 2 else None
sink, speech, last, t_ids = None, [], None, 0
while True:
    try:
        now = time.time()
        if now - t_ids > 2:
            ns, nsp = ids(); t_ids = now
            if ns != sink or nsp != speech: sink, speech, last = ns, nsp, None  # force a resync after a restart or a new stream
        if sink is not None:
            v = vol(sink)
            if v and (v != last):
                for s in speech:
                    run("wpctl", "set-volume", str(s), "%.4f" % v[0]); run("wpctl", "set-mute", str(s), "1" if v[1] else "0")
                last = v
    except Exception as e:
        print("speech-volume-sync:", e, file=sys.stderr); time.sleep(2)
    time.sleep(0.25)
