# Shared helpers: audio loading, conv calibration, GNA layer setup (via libgnahost) and metrics.
import numpy as np, ctypes, os, sys, openvino as ov

def load_audio(path, frames, snr_db=5.0, seed=1):
    sp = np.fromfile(path, np.float32); rng = np.random.default_rng(seed)
    nz = np.convolve(rng.standard_normal(len(sp)).astype(np.float32), np.ones(4) / 4, "same")
    nz *= np.sqrt((sp ** 2).mean()) / np.sqrt((nz ** 2).mean()) / 10 ** (snr_db / 20)
    x = np.clip(sp + nz, -1, 1); k = min(len(x) // 2048, frames)
    return sp[:k * 2048], x[:k * 2048]

def snr(a, b): return 10 * np.log10((a.astype(np.float64) ** 2).mean() / max(((a - b).astype(np.float64) ** 2).mean(), 1e-30))
def sisdr(est, ref):
    est = est - est.mean(); ref = ref - ref.mean(); a = (est @ ref) / (ref @ ref); t = a * ref
    return 10 * np.log10((t @ t) / max((est - t) @ (est - t), 1e-30))
def best_lag(est, ref, span=1500):
    n = len(est); cc = np.fft.irfft(np.fft.rfft(est, 2 * n) * np.conj(np.fft.rfft(ref, 2 * n)))
    lags = list(range(-span, span + 1)); return lags[int(np.argmax([cc[l % (2 * n)] for l in lags]))]
def aligned(est, clean, lag):
    return (est[lag:], clean[:len(est) - lag]) if lag >= 0 else (est[:lag], clean[-lag:len(est)])

def const_data(node):
    while node.get_type_name() != "Constant": node = node.input_value(0).get_node()
    return node.get_data().astype(np.float32)

class FloatModel:
    """Original model on CPU, streaming 2048-sample frames with state feedback; optional calibration of conv inputs."""
    def __init__(self, core, xml="m.xml", binf="m.bin", extra_outputs=None, threads=None):
        self.m = core.read_model(xml, binf); self.ops = {o.get_friendly_name(): o for o in self.m.get_ordered_ops()}
        self.n_orig = len(self.m.outputs)
        if extra_outputs: self.m.add_outputs([self.ops[n].input_value(0) for n in extra_outputs])
        cfg = {"INFERENCE_NUM_THREADS": threads} if threads else {}
        self.cm = core.compile_model(self.m, "CPU", cfg); self.rq = self.cm.create_infer_request()
        self.in_names = [[nm for nm in i.get_names()][0] for i in self.cm.inputs]
        self.out_names = [[nm for nm in o.get_names()][0] for o in self.cm.outputs[:self.n_orig]]
        self.st = [(i, self.out_names.index(n.replace("inp_", "out_"))) for i, n in enumerate(self.in_names) if n.startswith("inp_state")]
        self.reset()
    def reset(self): self.states = {i: np.zeros(list(self.cm.inputs[i].shape), np.float32) for i, _ in self.st}
    def frame(self, x):
        feed = {self.cm.inputs[self.in_names.index("input")]: x[None]}
        for i, v in self.states.items(): feed[self.cm.inputs[i]] = v
        res = self.rq.infer(feed)
        for i, o in self.st: self.states[i] = res[self.cm.outputs[o]]
        return res[self.cm.outputs[self.out_names.index("output")]].ravel().copy(), res

def calibrate(core, names, audio):
    fm = FloatModel(core, extra_outputs=names); xmax = np.zeros(len(names))
    for f in range(len(audio) // 2048):
        _, res = fm.frame(audio[f * 2048:(f + 1) * 2048])
        for k in range(len(names)): xmax[k] = max(xmax[k], float(np.abs(res[fm.cm.outputs[fm.n_orig + k]]).max()))
    return xmax

def load_gnahost():
    path = os.path.abspath(os.environ.get("GNAHOST") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "libgnahost.so"))
    st = os.stat(path)
    if st.st_uid != os.getuid() or (st.st_mode & 0o022): sys.exit(f"refusing to load {path}: not owned by the current user or group/world-writable")
    gh = ctypes.CDLL(path); gh.gh_last_us.restype = ctypes.c_double
    if gh.gh_open() != 0: sys.exit("gna open failed")
    return gh

class GnaConv:
    """One Convolution on GNA: int16 input/weights, int32 accumulators dequantized to float (no bias, no activation)."""
    def __init__(self, gh, conv, xmax):
        self.gh = gh; W = const_data(conv.input_value(1).get_node()); F, C, KH, KW = W.shape
        X = list(conv.input(0).get_shape()); self.H, self.Wd = X[2], X[3]; a = conv.get_attributes(); SH, SW = a["strides"]; PH, PW = a["pads_begin"]
        self.C, self.F = C, F; self.Cp = (C + 7) // 8 * 8; O = list(conv.get_output_shape(0)); self.OH, self.OW = O[2], O[3]
        Wp = np.zeros((F, self.Cp, KH, KW), np.float32); Wp[:, :C] = W
        self.sx = 2 ** 14 / (max(xmax, 1e-9) * 1.2); wsum = np.abs(W).reshape(F, -1).sum(1).max()
        self.sw = min(32767 / np.abs(W).max(), 2 ** 30 / (wsum * 2 ** 14 * 1.2))
        wq = np.clip(np.round(Wp * self.sw), -32768, 32767).astype(np.int16); wn = np.ascontiguousarray(wq.transpose(0, 2, 3, 1))
        self.id = gh.gh_layer(self.H, self.Wd, self.Cp, F, KH, KW, SH, SW, PH, PW, wn.ctypes.data_as(ctypes.c_void_p))
        if self.id < 0: sys.exit(f"layer {conv.get_friendly_name()} create failed {self.id}")
        self.xp = np.zeros((1, self.Cp, self.H, self.Wd), np.float32); self.out = np.empty(self.OH * self.OW * F, np.int32); self.us = 0.0
    def __call__(self, X):
        self.xp[:, :self.C] = X
        xq = np.ascontiguousarray(np.clip(np.round(self.xp * self.sx), -32768, 32767).astype(np.int16).transpose(0, 2, 3, 1))
        r = self.gh.gh_run(self.id, xq.ctypes.data_as(ctypes.c_void_p), self.out.ctypes.data_as(ctypes.c_void_p))
        if r: sys.exit(f"gna_run failed {r}")
        self.us = self.gh.gh_last_us()
        return self.out.reshape(self.OH, self.OW, self.F).transpose(2, 0, 1)[None].astype(np.float32) / (self.sx * self.sw)
