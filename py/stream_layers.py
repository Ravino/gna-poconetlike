import openvino as ov, numpy as np, subprocess, sys, os
LAYERS=sys.argv[2].split(",") if len(sys.argv)>2 else ["Conv_62/WithoutBiases","Conv_93/WithoutBiases","Conv_124/WithoutBiases","Conv_2030/WithoutBiases","Conv_1754/WithoutBiases","Conv_1492/WithoutBiases","Conv_826/WithoutBiases","Conv_1230/WithoutBiases"]
wavf=sys.argv[1]
core=ov.Core(); m=core.read_model("m.xml","m.bin")
ops={op.get_friendly_name():op for op in m.get_ordered_ops()}
n_orig=len(m.outputs)
add=[]
for n in LAYERS:
    c=ops[n]; add+= [c.input_value(0), c.output(0)]
m.add_outputs(add)
cm=core.compile_model(m,"CPU"); req=cm.create_infer_request()
# state mapping
in_names={ [nm for nm in i.get_names()][0]:i for i in cm.inputs}
out_by_name={}
for k,o in enumerate(cm.outputs[:n_orig]): out_by_name[[nm for nm in o.get_names()][0]]=o
sp=np.fromfile(wavf,np.float32); rng=np.random.default_rng(1)
sp=sp[:16000*6]
noise=rng.standard_normal(len(sp)).astype(np.float32); noise=np.convolve(noise,np.ones(4)/4,"same")
noise*=np.sqrt((sp**2).mean())/np.sqrt((noise**2).mean())/10**(5/20)   # 5 dB SNR
x=(sp+noise)[:len(sp)//2048*2048]; x=np.clip(x,-1,1)
states={n:np.zeros(list(i.shape),np.float32) for n,i in in_names.items() if n.startswith("inp_state")}
K=min(10,len(x)//2048-1); cap=None
for step in range(K+1):
    feed={in_names["input"]:x[step*2048:(step+1)*2048][None]}
    for n,v in states.items(): feed[in_names[n]]=v
    res=req.infer(feed)
    for n in list(states): states[n]=res[out_by_name[n.replace("inp_","out_")]]
caps=[(res[cm.outputs[n_orig+2*i]],res[cm.outputs[n_orig+2*i+1]]) for i in range(len(LAYERS))]
for name,(X,Y) in zip(LAYERS,caps):
    op=ops[name]; wn=op.input_value(1).get_node()
    while wn.get_type_name()!="Constant": wn=wn.input_value(0).get_node()
    W=wn.get_data().astype(np.float32); F,C,KH,KW=W.shape; _,_,H,Wd=X.shape
    Cp=(C+7)//8*8
    Xp=np.zeros((1,Cp,H,Wd),np.float32); Xp[:,:C]=X; Wp=np.zeros((F,Cp,KH,KW),np.float32); Wp[:,:C]=W
    xmax=np.abs(X).max(); sx=2**14/xmax
    wsum=np.abs(W).reshape(F,-1).sum(1).max()          # worst-case |acc| = wsum*xmax_q*sw
    sw=min(32767/np.abs(W).max(), 2**30/(wsum*2**14))
    xq=np.clip(np.round(Xp*sx),-32768,32767).astype(np.int16); wq=np.clip(np.round(Wp*sw),-32768,32767).astype(np.int16)
    xq.transpose(0,2,3,1).copy().tofile("in.bin"); wq.transpose(0,2,3,1).copy().tofile("w.bin")
    PW=0
    r=subprocess.run(["./gna_conv",str(H),str(Wd),str(Cp),str(F),"1",str(PW),"in.bin","w.bin","out.bin"],capture_output=True,text=True,env={**os.environ,"LD_LIBRARY_PATH":"/usr/local/lib"})
    if r.returncode:
        print(f"{name}: C={C}->{Cp} F={F} in {H}x{Wd}: GNA FAIL: {r.stderr.strip()[:120]}"); continue
    OH,OW=Y.shape[2],Y.shape[3]
    o=np.fromfile("out.bin",np.int32).reshape(OH,OW,F).transpose(2,0,1)[None].astype(np.float64)/(sx*sw)
    err=o-Y; snr=10*np.log10((Y.astype(np.float64)**2).mean()/max((err**2).mean(),1e-30))
    acc=np.abs(np.fromfile("out.bin",np.int32).astype(np.int64)).max()
    print(f"{name}: C={C}->{Cp} F={F} in {H}x{Wd}: SNR={snr:.1f} dB, acc {acc/2**31*100:.0f}% of int32")
