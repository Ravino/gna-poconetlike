# usage: hybrid_run.py test.f32 calib.f32 [frames]
# Hybrid run of noise-suppression-poconetlike-0001: every 3x3/1x1 Convolution executes on GNA (int16, per-layer
# calibrated scales, int32 accumulators dequantized on CPU); everything else runs in OpenVINO on CPU.
# The conv outputs are fed back as extra Parameters of a cut graph; convs run in dependency order (one pass per level).
import openvino as ov, openvino.opset13 as ops, numpy as np, ctypes, os, sys, time, collections
FR=int(sys.argv[3]) if len(sys.argv)>3 else 16
core=ov.Core(); m=core.read_model("m.xml","m.bin")
all_convs=[op for op in m.get_ordered_ops() if op.get_type_name()=="Convolution"]
gconvs=[c for c in all_convs if list(c.input(1).get_shape())[2:]!=[1,256]]            # STFT conv stays on CPU
names=[c.get_friendly_name() for c in gconvs]
# ---- dependency levels
lvl={}
for op in m.get_ordered_ops():
    l=0
    for i in range(op.get_input_size()): l=max(l,lvl.get(op.input_value(i).get_node().get_friendly_name(),0))
    if op in gconvs or op.get_friendly_name() in names: l+=1
    lvl[op.get_friendly_name()]=l
clevel={n:lvl[n] for n in names}; maxlvl=max(clevel.values())
# ---- audio
def load(p,n):
    sp=np.fromfile(p,np.float32); rng=np.random.default_rng(1)
    nz=np.convolve(rng.standard_normal(len(sp)).astype(np.float32),np.ones(4)/4,"same"); nz*=np.sqrt((sp**2).mean())/np.sqrt((nz**2).mean())/10**(5/20)
    x=np.clip(sp+nz,-1,1); k=min(len(x)//2048,n); return sp[:k*2048],x[:k*2048]
clean,xin=load(sys.argv[1],FR); _,xcal=load(sys.argv[2],12)
# ---- float reference model + calibration of conv input ranges
mf=core.read_model("m.xml","m.bin"); opsf={o.get_friendly_name():o for o in mf.get_ordered_ops()}
n_orig=len(mf.outputs); cm0=core.compile_model(mf,"CPU"); rq0=cm0.create_infer_request()
in_names=[ [nm for nm in i.get_names()][0] for i in cm0.inputs]; out_names=[[nm for nm in o.get_names()][0] for o in cm0.outputs]
st_pairs=[(i,out_names.index(n.replace("inp_","out_"))) for i,n in enumerate(in_names) if n.startswith("inp_state")]
def run_float(rq,cmod,x,collect=None):
    states={i:np.zeros(list(cmod.inputs[i].shape),np.float32) for i,_ in st_pairs}; outs=[]; times=[]
    for f in range(len(x)//2048):
        feed={cmod.inputs[in_names.index("input")]:x[f*2048:(f+1)*2048][None]}
        for i,v in states.items(): feed[cmod.inputs[i]]=v
        t0=time.perf_counter(); res=rq.infer(feed); times.append(time.perf_counter()-t0)
        for i,o in st_pairs: states[i]=res[cmod.outputs[o]]
        outs.append(res[cmod.outputs[out_names.index("output")]].ravel().copy())
        if collect is not None: collect(res)
    return np.concatenate(outs),times
# calibration run on the float model with extra outputs
mc=core.read_model("m.xml","m.bin"); opsc={o.get_friendly_name():o for o in mc.get_ordered_ops()}
mc.add_outputs([opsc[n].input_value(0) for n in names]); cmc=core.compile_model(mc,"CPU"); rqc=cmc.create_infer_request()
xmax=np.zeros(len(names),np.float64)
def coll(res):
    for k in range(len(names)): xmax[k]=max(xmax[k],float(np.abs(res[cmc.outputs[n_orig+k]]).max()))
run_float(rqc,cmc,xcal,coll)
yref,tf=run_float(rq0,cm0,xin)                                   # float reference on the test audio
# ---- cut graph: conv outputs become Parameters, conv inputs become extra Results
m2=core.read_model("m.xml","m.bin"); ops2={o.get_friendly_name():o for o in m2.get_ordered_ops()}
Ps=[]; G=[ops2[n] for n in names]
for c in G:
    P=ops.parameter(list(c.get_output_shape(0)),np.float32,name="P_"+c.get_friendly_name()); Ps.append(P)
    for ti in c.output(0).get_target_inputs(): ti.replace_source_output(P.output(0))
outs=[r.input_value(0) for r in m2.get_results()]+[c.input_value(0) for c in G]
m2n=ov.Model(outs,m2.get_parameters()+Ps); cm2=core.compile_model(m2n,"CPU"); rq2=cm2.create_infer_request()
# ---- GNA layers
def load_gnahost():
    # default: build/libgnahost.so inside the project (make); GNAHOST may override. Refuse files that another user
    # owns or that are group/world-writable (the library runs with this process's privileges).
    path=os.path.abspath(os.environ.get("GNAHOST") or os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","build","libgnahost.so"))
    st=os.stat(path)
    if st.st_uid!=os.getuid() or (st.st_mode & 0o022):
        sys.exit(f"refusing to load {path}: must be owned by the current user and not group/world-writable")
    return ctypes.CDLL(path)
gh=load_gnahost(); gh.gh_last_us.restype=ctypes.c_double
assert gh.gh_open()==0, "gna open failed"
class L: pass
layers=[]
def wconst(c):
    n=c.input_value(1).get_node()
    while n.get_type_name()!="Constant": n=n.input_value(0).get_node()
    return n.get_data().astype(np.float32)
for k,c in enumerate(G):
    W=wconst(c); F,C,KH,KW=W.shape; X=list(c.input(0).get_shape()); H,Wd=X[2],X[3]; a=c.get_attributes(); SH,SW=a["strides"]; PH,PW=a["pads_begin"]
    Cp=(C+7)//8*8; Wp=np.zeros((F,Cp,KH,KW),np.float32); Wp[:,:C]=W
    sx=2**14/(max(xmax[k],1e-9)*1.2); wsum=np.abs(W).reshape(F,-1).sum(1).max(); sw=min(32767/np.abs(W).max(),2**30/(wsum*2**14*1.2))
    wq=np.clip(np.round(Wp*sw),-32768,32767).astype(np.int16); wnhwc=np.ascontiguousarray(wq.transpose(0,2,3,1))
    lid=gh.gh_layer(H,Wd,Cp,F,KH,KW,SH,SW,PH,PW,wnhwc.ctypes.data_as(ctypes.c_void_p))
    if lid<0: sys.exit(f"layer {names[k]} create failed {lid}")
    l=L(); l.id=lid; l.sx=sx; l.sw=sw; l.C=C; l.Cp=Cp; l.F=F; l.H=H; l.W=Wd; l.OH=list(c.get_output_shape(0))[2]; l.OW=list(c.get_output_shape(0))[3]; layers.append(l)
def gna_conv(k,X):
    l=layers[k]; Xp=np.zeros((1,l.Cp,l.H,l.W),np.float32); Xp[:,:l.C]=X
    xq=np.ascontiguousarray(np.clip(np.round(Xp*l.sx),-32768,32767).astype(np.int16).transpose(0,2,3,1))
    out=np.empty((l.OH*l.OW*l.F,),np.int32)
    r=gh.gh_run(l.id,xq.ctypes.data_as(ctypes.c_void_p),out.ctypes.data_as(ctypes.c_void_p))
    if r: sys.exit(f"gna_run {names[k]} failed {r}")
    return (out.reshape(l.OH,l.OW,l.F).transpose(2,0,1)[None].astype(np.float32))/(l.sx*l.sw), gh.gh_last_us()
# ---- hybrid streaming
in2=[[nm for nm in i.get_names()][0] for i in cm2.inputs]; n_res=len(m2.get_results())
states={i:np.zeros(list(cm2.inputs[i].shape),np.float32) for i,_ in st_pairs}
Pv=[np.zeros(list(c.get_output_shape(0)),np.float32) for c in G]
yh=[]; t_cpu=[]; t_gna=[]; npass=0
for f in range(len(xin)//2048):
    feed={cm2.inputs[in2.index("input")]:xin[f*2048:(f+1)*2048][None]}
    for i,v in states.items(): feed[cm2.inputs[i]]=v
    tc=0.0; tg=0.0
    for lv in range(1,maxlvl+2):
        for k,P in enumerate(Ps): feed[cm2.inputs[len(in2)-len(Ps)+k]]=Pv[k]
        t0=time.perf_counter(); res=rq2.infer(feed); tc+=time.perf_counter()-t0; npass+=1
        if lv>maxlvl: break
        for k,n in enumerate(names):
            if clevel[n]==lv:
                Pv[k],us=gna_conv(k,res[cm2.outputs[n_res+k]]); tg+=us
    for i,o in st_pairs: states[i]=res[cm2.outputs[o]]
    yh.append(res[cm2.outputs[out_names.index("output")]].ravel().copy()); t_cpu.append(tc); t_gna.append(tg/1e6)
yh=np.concatenate(yh)
def snr(a,b): return 10*np.log10((a.astype(np.float64)**2).mean()/max(((a-b).astype(np.float64)**2).mean(),1e-30))
def sisdr(est,ref):
    est=est-est.mean(); ref=ref-ref.mean(); a=(est@ref)/(ref@ref); t=a*ref; return 10*np.log10((t@t)/max((est-t)@(est-t),1e-30))
def best_lag(est,ref):
    n=len(est); cc=np.fft.irfft(np.fft.rfft(est,2*n)*np.conj(np.fft.rfft(ref,2*n))); lags=list(range(-1500,1501)); vals=[cc[l%(2*n)] for l in lags]; return lags[int(np.argmax(vals))]
lag=best_lag(yref,clean[:len(yref)])
def aligned(est): 
    if lag>=0: return est[lag:], clean[:len(est)-lag]
    return est[:lag], clean[-lag:len(est)]
e1,r1=aligned(yref); e2,r2=aligned(yh); e0,r0=aligned(xin)
skip=4*2048
print(f"convs on GNA: {len(G)} of {len(all_convs)}, dependency levels: {maxlvl}, frames: {len(xin)//2048}")
print(f"hybrid vs float model output: SNR {snr(yref[skip:],yh[skip:]):.1f} dB")
print(f"SI-SDR vs clean speech (lag {lag}): noisy input {sisdr(e0[skip:],r0[skip:]):.2f} dB | float model {sisdr(e1[skip:],r1[skip:]):.2f} dB | hybrid {sisdr(e2[skip:],r2[skip:]):.2f} dB")
print(f"float CPU model: {np.median(tf)*1e3:.1f} ms/frame (median)")
print(f"hybrid: GNA conv time {np.median(t_gna)*1e3:.1f} ms/frame, CPU non-conv {np.median(t_cpu)*1e3:.1f} ms/frame in {maxlvl+1} passes (graph re-run per level; real pipeline would run the CPU part once)")
