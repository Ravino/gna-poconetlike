# usage: power_nspipe.py <seconds_per_segment> <rounds>      (cwd: work/, bundle in ../build/bundle, input ../build/in_s_84.f32)
# Real-time (1 frame / 128 ms) package power from RAPL for the C++ runtimes, whole model on CPU vs GNA hybrid, CPU threads default / 2.
# Each mode is bracketed by idle measurements; the mode's power is reported over the mean of its two neighbouring idle segments.
import subprocess, time, sys, statistics as st, os
T = float(sys.argv[1]); R = int(sys.argv[2]); RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"
def energy(): return int(subprocess.run(["sudo", "-n", "cat", RAPL], capture_output=True, text=True).stdout)
def idle():
    e0, t0 = energy(), time.time(); time.sleep(T); return (energy() - e0) / 1e6 / (time.time() - t0)
def run(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1); e0 = t0 = None; res = None
    for line in p.stdout:
        if line.startswith("PACED_START"): e0, t0 = energy(), time.time()
        elif line.startswith("PACED_END"): res = (energy() - e0) / 1e6 / (time.time() - t0); frames = int(line.split()[1])
    p.wait(); return res
modes = [("float, CPU threads default", ["../build/nspipe", "float", "m.xml", "../build/in_s_84.f32", "/dev/null", "0", str(T)]),
         ("float, CPU threads 2", ["../build/nspipe", "float", "m.xml", "../build/in_s_84.f32", "/dev/null", "2", str(T)]),
         ("hybrid, CPU threads default", ["../build/nspipe", "hybrid", "../build/bundle", "../build/in_s_84.f32", "/dev/null", "0", str(T)]),
         ("hybrid, CPU threads 2", ["../build/nspipe", "hybrid", "../build/bundle", "../build/in_s_84.f32", "/dev/null", "2", str(T)])]
res = {n: [] for n, _ in modes}; idles = []
for r in range(R):
    prev = idle(); idles.append(prev)
    for n, cmd in modes:
        p = run(cmd); nxt = idle(); idles.append(nxt); res[n].append((p, (prev + nxt) / 2)); prev = nxt
    print(f"round {r + 1}/{R} done", flush=True)
print(f"idle package power: median {st.median(idles):.1f} W (min {min(idles):.1f}, max {max(idles):.1f}) over {len(idles)} segments of {T:.0f} s")
for n, _ in modes:
    d = [p - b for p, b in res[n]]; print(f"{n:30s}: +{st.median(d):5.2f} W over neighbouring idle (min {min(d):.2f}, max {max(d):.2f}) -> {st.median(d) * 0.128:.3f} J/frame")
