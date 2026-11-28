# usage: export_bundle.py bundle_dir calib1.f32[,calib2.f32,...]    (cwd has m.xml/m.bin; needs build/libgnahost.so only for nothing - no GNA access here)
# Cuts the Intel model at the GNA convolutions and writes a bundle for the C++ runtime (build/nspipe):
#   seg<N>.xml/.bin  CPU segments (FP16 weights), gna.bin (int16 weights NHWC + float input scales + float filter scales per conv),
#   manifest.txt     tensors, schedule (RUN_GNA / RUN_SEG), state feedback, input/output.
import openvino as ov, openvino.opset13 as ops, numpy as np, os, sys, collections, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsgna as ng
out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
core = ov.Core(); m = core.read_model("m.xml", "m.bin"); order = m.get_ordered_ops()
convs = [o for o in order if o.get_type_name() == "Convolution"]
G = [c for c in convs if list(c.input(1).get_shape())[2:] != [1, 256]]; gname = [c.get_friendly_name() for c in G]; gset = set(gname)
byname = {o.get_friendly_name(): o for o in order}
isconst = {}; lvl = {}
for o in order:
    t = o.get_type_name(); n = o.get_friendly_name()
    srcs = [o.input_value(i).get_node().get_friendly_name() for i in range(o.get_input_size())]
    isconst[n] = (t == "Constant") or (t not in ("Parameter", "Result") and len(srcs) > 0 and all(isconst[s] for s in srcs))
    lvl[n] = max([lvl[s] for s in srcs], default=0) + (1 if n in gset else 0)
maxlvl = max(lvl[n] for n in gname)
def seg_of(n):
    o = byname[n]
    return None if (isconst[n] or o.get_type_name() in ("Parameter", "Result") or n in gset) else lvl[n]
seg_nodes = collections.defaultdict(list)
for o in order:
    s = seg_of(o.get_friendly_name())
    if s is not None: seg_nodes[s].append(o)
def okey(out): return (out.get_node().get_friendly_name(), out.get_index())
need = collections.defaultdict(set)
for o in order:
    n = o.get_friendly_name()
    for i in range(o.get_input_size()):
        src = o.input_value(i); ss = seg_of(src.get_node().get_friendly_name())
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
tid = {}; tshape = {}; ttype = {}
def T(key, shape=None):
    if key not in tid:
        o = byname[key[0]].output(key[1]); tid[key] = len(tid); tshape[key] = list(o.get_shape()); ttype[key] = str(o.get_element_type().get_type_name())
    return tid[key]
sched = []; segs_out = []
for s in range(0, maxlvl + 1):
    for k, n in enumerate(gname):
        if lvl[n] == s: sched.append(("GNA", k))
    if s not in seg_nodes: continue
    ms = core.read_model("m.xml", "m.bin"); bn = {o.get_friendly_name(): o for o in ms.get_ordered_ops()}
    ek = ext_keys_of(s); Ps = []
    for key in ek:
        src = bn[key[0]].output(key[1]); P = ops.parameter(list(src.get_shape()), src.get_element_type(), name="x_%s_%d" % key)
        for ti in src.get_target_inputs(): ti.replace_source_output(P.output(0))
        Ps.append(P)
    ok = sorted(need[s]); outs = [bn[k[0]].output(k[1]) for k in ok]
    extra = [o.output(0) for o in bn.values() if o.get_type_name() == "MatMul" and (o.get_friendly_name(), 0) not in need[s] and o.get_friendly_name() in {x.get_friendly_name() for x in seg_nodes[s]}]
    mdl = ov.Model(outs + extra, Ps, name="seg%d" % s)
    ov.save_model(mdl, os.path.join(out_dir, "seg%d.xml" % s), compress_to_fp16=True)
    segs_out.append((s, [T(k) for k in ek], [T(k) for k in ok])); sched.append(("SEG", s))
# ---- model I/O
params = m.get_parameters(); results = m.get_results(); fm = ng.FloatModel(core)
pnames = [[nm for nm in p.get_output_tensor(0).get_names()][0] for p in params]; pkey = {pn: (p.get_friendly_name(), 0) for pn, p in zip(pnames, params)}
rkey = {fm.out_names[i]: okey(r.input_value(0)) for i, r in enumerate(results)}
state_pairs = [(n, n.replace("inp_", "out_")) for n in pnames if n.startswith("inp_state")]
# ---- GNA layers: scales from calibration
xcal = np.concatenate([ng.load_audio(p, 12)[1] for p in sys.argv[2].split(",")])
xc, yf = ng.calibrate(core, gname, xcal)
class FakeGH:   # exporter does not touch the hardware; GnaConv only needs gh_layer to hand out ids
    def gh_layer(self, *a): return 0
layers = [ng.GnaConv(FakeGH(), c, xc[k], yf[k], True) for k, c in enumerate(G)]
gl = []; blob = bytearray(); lines = []
for k, (c, L) in enumerate(zip(G, layers)):
    W = ng.const_data(c.input_value(1).get_node()); F, C, KH, KW = W.shape; a = c.get_attributes()
    V = W / L.sxc[:C].reshape(1, C, 1, 1); Vq = np.clip(np.round(V * L.swf.reshape(F, 1, 1, 1)), -32768, 32767).astype(np.int16)
    Wp = np.zeros((F, L.Cp, KH, KW), np.int16); Wp[:, :C] = Vq; wn = np.ascontiguousarray(Wp.transpose(0, 2, 3, 1))
    off = len(blob); blob += wn.tobytes(); blob += L.sxc.astype(np.float32).tobytes(); blob += L.swf.astype(np.float32).tobytes()
    inkey = okey(c.input_value(0)); lines.append("GNA %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d" % (k, T(inkey), T((gname[k], 0)), L.H, L.Wd, L.Cp, L.C, F, KH, KW, a["strides"][0], a["strides"][1], a["pads_begin"][0], a["pads_begin"][1], off))
open(os.path.join(out_dir, "gna.bin"), "wb").write(bytes(blob))
with open(os.path.join(out_dir, "manifest.txt"), "w") as f:
    f.write("INPUT %d\nOUTPUT %d\n" % (T(pkey["input"]), T(rkey["output"])))
    for pn, on in state_pairs: f.write("STATE %d %d\n" % (T(pkey[pn]), T(rkey[on])))
    for s, ins, outs in segs_out: f.write("SEG %d seg%d.xml %d %s %d %s\n" % (s, s, len(ins), " ".join(map(str, ins)), len(outs), " ".join(map(str, outs))))
    for l in lines: f.write(l + "\n")
    for kind, v in sched: f.write("RUN %s %d\n" % (kind, v))
    for key, i in sorted(tid.items(), key=lambda kv: kv[1]): f.write("T %d %s %d %s\n" % (i, ttype[key], len(tshape[key]), " ".join(map(str, tshape[key]))))
print("bundle:", out_dir, "segments:", len(segs_out), "gna layers:", len(layers), "tensors:", len(tid), "gna.bin MB: %.1f" % (len(blob) / 1e6))
