# usage: hybrid_seg.py test.f32 calib.f32 [frames] [threads] [power_seconds]
# Segmented hybrid: the graph is cut at the GNA convolutions; each CPU segment is compiled once and run once per frame,
# the 55 convolutions run on GNA in dependency order. Reports accuracy, per-frame timing and (optional) paced power.
import openvino as ov, openvino.opset13 as ops, numpy as np, os, sys, time, subprocess, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsgna as ng
FR = int(sys.argv[3]) if len(sys.argv) > 3 else 16
THREADS = int(sys.argv[4]) if len(sys.argv) > 4 and int(sys.argv[4]) > 0 else None
PSEC = float(sys.argv[5]) if len(sys.argv) > 5 else 0
core = ov.Core(); m = core.read_model("m.xml", "m.bin"); order = m.get_ordered_ops()
convs = [o for o in order if o.get_type_name() == "Convolution"]
G = [c for c in convs if list(c.input(1).get_shape())[2:] != [1, 256]]; gname = [c.get_friendly_name() for c in G]; gset = set(gname)
byname = {o.get_friendly_name(): o for o in order}
# ---- classification: const subgraphs, levels
isconst = {}; lvl = {}
for o in order:
    t = o.get_type_name(); n = o.get_friendly_name()
    srcs = [o.input_value(i).get_node().get_friendly_name() for i in range(o.get_input_size())]
    isconst[n] = (t == "Constant") or (t not in ("Parameter", "Result") and len(srcs) > 0 and all(isconst[s] for s in srcs))
    l = max([lvl[s] for s in srcs], default=0)
    lvl[n] = l + 1 if n in gset else l
maxlvl = max(lvl[n] for n in gname)
def seg_of(n):  # CPU segment of a node, None if not a segment node
    o = byname[n]; t = o.get_type_name()
    if isconst[n] or t in ("Parameter", "Result") or n in gset: return None
    return lvl[n]
seg_nodes = collections.defaultdict(list)
for o in order:
    s = seg_of(o.get_friendly_name())
    if s is not None: seg_nodes[s].append(o)
def okey(out): return (out.get_node().get_friendly_name(), out.get_index())
# ---- needed outputs per segment, external inputs per segment
need = collections.defaultdict(set)      # seg -> output keys that must be exported
for o in order:
    n = o.get_friendly_name()
    for i in range(o.get_input_size()):
        src = o.input_value(i); sn = src.get_node().get_friendly_name(); ss = seg_of(sn)
        if ss is None: continue
        cs = seg_of(n)
        if o.get_type_name() == "Result" or n in gset or (cs is not None and cs != ss): need[ss].add(okey(src))
def ext_keys_of(s):
    keys = []
    for o in seg_nodes[s]:
        for i in range(o.get_input_size()):
            src = o.input_value(i); sn = src.get_node().get_friendly_name()
            if isconst[sn] or seg_of(sn) == s: continue
            if okey(src) not in keys: keys.append(okey(src))
    return keys
def build_segment(s):
    # fresh copy of the model, every external tensor replaced by a Parameter, only this segment's exports kept
    ms = core.read_model("m.xml", "m.bin"); bn = {o.get_friendly_name(): o for o in ms.get_ordered_ops()}
    ek = ext_keys_of(s); Ps = []
    for key in ek:
        src = bn[key[0]].output(key[1]); P = ops.parameter(list(src.get_shape()), src.get_element_type(), name="x_%s_%d" % key)
        for ti in src.get_target_inputs(): ti.replace_source_output(P.output(0))
        Ps.append(P)
    outs_keys = sorted(need[s]); outs = [bn[k[0]].output(k[1]) for k in outs_keys]
    # exporting MatMul results as extra (unused) outputs keeps the CPU plugin from fusing a following Multiply into them:
    # that fusion fails its scale-size check for the cut attention blocks (dnnl_postops_composer)
    extra = [o.output(0) for o in bn.values() if o.get_type_name() == "MatMul" and (o.get_friendly_name(), 0) not in need[s] and any(o is x for x in [bn[n.get_friendly_name()] for n in seg_nodes[s]])]
    mdl = ov.Model(outs + extra, Ps, name="seg%d" % s)
    cfg = {"INFERENCE_NUM_THREADS": THREADS} if THREADS else {}
    if os.environ.get("PROFILE"): cfg["PERF_COUNT"] = True
    try: cm = core.compile_model(mdl, "CPU", cfg)
    except RuntimeError as e:
        kinds = sorted(set(o.get_type_name() for o in mdl.get_ordered_ops()))
        sys.exit(f"segment {s} failed to compile: {str(e).splitlines()[-1][:150]}; ops: {kinds}; convs: {[o.get_friendly_name() for o in mdl.get_ordered_ops() if 'Convolution' in o.get_type_name()]}")
    return cm, cm.create_infer_request(), ek, outs_keys
segs = {s: build_segment(s) for s in sorted(seg_nodes) if need[s] or True}
# ---- audio, calibration, GNA layers
clean, xin = ng.load_audio(sys.argv[1], FR); xcal = np.concatenate([ng.load_audio(pth, 12)[1] for pth in sys.argv[2].split(',')])   # calibration: comma-separated files
xc, yf = ng.calibrate(core, gname, xcal); gh = ng.load_gnahost(); PERCH = os.environ.get("PERCH", "1") != "0"
layers = [ng.GnaConv(gh, c, xc[k], yf[k], PERCH) for k, c in enumerate(G)]
lvl_convs = collections.defaultdict(list)
for k, n in enumerate(gname): lvl_convs[lvl[n]].append(k)
# ---- model parameters / results mapping
params = m.get_parameters(); results = m.get_results()
fm = ng.FloatModel(core)                                    # float reference (also gives the names)
pnames = [[nm for nm in p.get_output_tensor(0).get_names()][0] for p in params]
pkey = {pn: (p.get_friendly_name(), 0) for pn, p in zip(pnames, params)}
rkey = {}
for i, r in enumerate(results): rkey[fm.out_names[i]] = okey(r.input_value(0))
state_pairs = [(n, n.replace("inp_", "out_")) for n in pnames if n.startswith("inp_state")]
gna_us = [0.0]
def hybrid_frame(x, states, timing=None):
    store = {pkey["input"]: x[None]}
    for pn, on in state_pairs: store[pkey[pn]] = states[pn]
    tc = tg = 0.0
    for s in range(0, maxlvl + 1):
        for k in lvl_convs.get(s, []):
            c = G[k]; t0 = time.perf_counter(); y = layers[k](store[okey(c.input_value(0))]); tg += time.perf_counter() - t0
            store[(gname[k], 0)] = y
        if s in segs:
            cm, rq, ext_keys, out_keys = segs[s]
            feed = {cm.inputs[i]: store[k] for i, k in enumerate(ext_keys)}
            t0 = time.perf_counter(); res = rq.infer(feed); tc += time.perf_counter() - t0
            for j, k in enumerate(out_keys): store[k] = res[cm.outputs[j]]
    # remaining GNA convs of the last level feed nothing else (all consumed above)
    out = store[rkey["output"]].ravel().copy()
    for pn, on in state_pairs: states[pn] = store[rkey[on]]
    if timing is not None: timing.append((tc, tg))
    return out
# ---- accuracy run
states = {pn: np.zeros(list(params[pnames.index(pn)].get_output_shape(0)), np.float32) for pn, _ in state_pairs}
yh = []; timing = []; yref = []; tf = []
for f in range(len(xin) // 2048):
    x = xin[f * 2048:(f + 1) * 2048]
    t0 = time.perf_counter(); yr, _ = fm.frame(x); tf.append(time.perf_counter() - t0); yref.append(yr)
    yh.append(hybrid_frame(x, states, timing))
yh = np.concatenate(yh); yref = np.concatenate(yref); lag = ng.best_lag(yref, clean[:len(yref)]); skip = 4 * 2048
e1, r1 = ng.aligned(yref, clean, lag); e2, r2 = ng.aligned(yh, clean, lag)
print(f"scales: {'per-channel' if PERCH else 'per-layer'}"); print(f"segments: {len(segs)} CPU segments, {len(G)} convs on GNA, levels {maxlvl}, frames {len(xin) // 2048}, CPU threads {THREADS or 'default'}")
print(f"hybrid vs float output SNR {ng.snr(yref[skip:], yh[skip:]):.1f} dB | SI-SDR vs clean: float {ng.sisdr(e1[skip:], r1[skip:]):.2f} dB, hybrid {ng.sisdr(e2[skip:], r2[skip:]):.2f} dB")
tc = np.median([t[0] for t in timing]) * 1e3; tg = np.median([t[1] for t in timing]) * 1e3
print(f"per frame (128 ms budget): float CPU model {np.median(tf) * 1e3:.1f} ms | hybrid {tc + tg:.1f} ms = CPU segments {tc:.1f} + GNA convs {tg:.1f} (GNA request time {sum(l.us for l in layers) / 1e3:.1f} ms)")
if os.environ.get("PROFILE"):
    agg = collections.Counter(); cnt = collections.Counter()
    st3 = {pn: np.zeros_like(v) for pn, v in states.items()}
    for s_, (cm_, rq_, _, _) in segs.items(): rq_.get_profiling_info()
    for f in range(4): hybrid_frame(xin[f * 2048:(f + 1) * 2048], st3)
    agg.clear()
    for s_, (cm_, rq_, _, _) in segs.items():
        for pi in rq_.get_profiling_info(): agg[pi.node_type] += pi.real_time.total_seconds() * 1e3 / 4; cnt[pi.node_type] += 1
    print("CPU time per frame by op kind (ms, mean over 4 frames, %d ops profiled):" % sum(cnt.values()), ", ".join("%s %.2f" % kv for kv in agg.most_common(10)))
# ---- paced power (real-time: one frame every 128 ms)
if PSEC > 0:
    RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"
    def energy(): return int(subprocess.run(["sudo", "-n", "cat", RAPL], capture_output=True, text=True).stdout)
    def paced(fn):
        e0 = energy(); t0 = time.perf_counter(); k = 0
        while time.perf_counter() - t0 < PSEC:
            fn(k); k += 1; wait = t0 + k * 0.128 - time.perf_counter()
            if wait > 0: time.sleep(wait)
        dt = time.perf_counter() - t0; return (energy() - e0) / 1e6 / dt, k
    xs = [xin[(i % (len(xin) // 2048)) * 2048:((i % (len(xin) // 2048)) + 1) * 2048] for i in range(len(xin) // 2048)]
    st2 = {pn: np.zeros_like(v) for pn, v in states.items()}
    res = {"idle": [], "float": [], "hybrid": []}
    for rnd in range(3):
        for name, fn in (("idle", lambda k: None), ("float", lambda k: fm.frame(xs[k % len(xs)])), ("hybrid", lambda k: hybrid_frame(xs[k % len(xs)], st2))):
            res[name].append(paced(fn)[0])
    base = float(np.median(res["idle"]))
    print(f"paced real-time power (pkg, median of 3x{PSEC:.0f}s): idle {base:.1f} W | float CPU model {np.median(res['float']):.1f} W (+{np.median(res['float']) - base:.1f}) | hybrid {np.median(res['hybrid']):.1f} W (+{np.median(res['hybrid']) - base:.1f})")
    print(f"energy per frame over idle: float {(np.median(res['float']) - base) * 0.128:.2f} J | hybrid {(np.median(res['hybrid']) - base) * 0.128:.2f} J")
