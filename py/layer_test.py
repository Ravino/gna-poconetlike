import openvino as ov, numpy as np, subprocess, sys, os
name=sys.argv[1] if len(sys.argv)>1 else "Conv_2030/WithoutBiases"
core=ov.Core(); m=core.read_model("m.xml","m.bin")
conv=[op for op in m.get_ordered_ops() if op.get_friendly_name()==name][0]
inp=conv.input_value(0); w_node=conv.input_value(1).get_node()
# follow Convert -> Constant if needed
while w_node.get_type_name()!="Constant": w_node=w_node.input_value(0).get_node()
W=w_node.get_data().astype(np.float32)           # [F,C,3,3]
m.add_outputs([inp, conv.output(0)])
cm=core.compile_model(m,"CPU")
req=cm.create_infer_request()
rng=np.random.default_rng(0)
x=(rng.standard_normal((1,2048))*0.05).astype(np.float32)   # noise-like test audio, 128 ms @16kHz
feed={cm.inputs[0]:x}
for i in cm.inputs[1:]: feed[i]=np.zeros(list(i.shape),dtype=np.float32)
res=req.infer(feed)
X=res[cm.outputs[-2]]; Y=res[cm.outputs[-1]]
print("W",W.shape,"X",None if X is None else X.shape,"Y",None if Y is None else Y.shape)
if X is None or Y is None: sys.exit("capture failed")
F,C,KH,KW=W.shape; _,_,H,Wd=X.shape
PH=1;PW=0
# pad channels to multiple of 8
Cp=(C+7)//8*8
Xp=np.zeros((1,Cp,H,Wd),np.float32); Xp[:,:C]=X
Wp=np.zeros((F,Cp,KH,KW),np.float32); Wp[:,:C]=W
sx=float(os.environ.get("SX",2**10))/np.abs(X).max(); sw=float(os.environ.get("SW",2**10))/np.abs(W).max()
xq=np.clip(np.round(Xp*sx),-32768,32767).astype(np.int16); wq=np.clip(np.round(Wp*sw),-32768,32767).astype(np.int16)
xq.transpose(0,2,3,1).copy().tofile("in.bin")          # NHWC
wq.transpose(0,2,3,1).copy().tofile("w.bin")           # F,KH,KW,C
r=subprocess.run(["./gna_conv",str(H),str(Wd),str(Cp),str(F),str(PH),str(PW),"in.bin","w.bin","out.bin"],capture_output=True,text=True,env={**os.environ,"LD_LIBRARY_PATH":"/usr/local/lib"})
print("gna rc",r.returncode,r.stderr.strip()[:200])
if r.returncode: sys.exit(1)
OH=Y.shape[2]; OW=Y.shape[3]
o=np.fromfile("out.bin",np.int32).reshape(OH,OW,F).transpose(2,0,1)[None].astype(np.float64)/(sx*sw)
err=o-Y
snr=10*np.log10((Y.astype(np.float64)**2).mean()/(err**2).mean())
print(f"layer {name}: float-vs-GNA(int16) SNR = {snr:.1f} dB, max|Y|={np.abs(Y).max():.3f}, max|err|={np.abs(err).max():.4f}")
# int32 accumulator headroom
acc=np.fromfile("out.bin",np.int32); print("max |acc|",int(np.abs(acc.astype(np.int64)).max()),"of 2^31 =",2**31)
