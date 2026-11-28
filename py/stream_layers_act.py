# usage: stream_layers_act.py wav.f32 [layer,layer,...]   (run from a dir with m.xml/m.bin; needs gna_conv_act in cwd)
# Real activations of the Intel model on speech+noise; each 3x3 conv runs on GNA with bias and fused leaky-ReLU (int16 out).
import openvino as ov, numpy as np, subprocess, sys, os, collections
LIB=os.environ.get("GNA_LIB","/usr/local/lib")
LAYERS=sys.argv[2].split(",") if len(sys.argv)>2 else ["Conv_62/WithoutBiases","Conv_93/WithoutBiases","Conv_124/WithoutBiases","Conv_2030/WithoutBiases","Conv_1754/WithoutBiases","Conv_1492/WithoutBiases","Conv_826/WithoutBiases","Conv_1230/WithoutBiases"]
core=ov.Core(); m=core.read_model("m.xml","m.bin"); ops={op.get_friendly_name():op for op in m.get_ordered_ops()}
cons=collections.defaultdict(list)
for op in m.get_ordered_ops():
    for i in range(op.get_input_size()): cons[op.input_value(i).get_node().get_friendly_name()].append(op)
def const_of(node):
    while node.get_type_name() in ("Convert","Reshape","Squeeze","Unsqueeze") : node=node.input_value(0).get_node()
    return node.get_data() if node.get_type_name()=="Constant" else None
def bias_of(conv):
    for c in cons[conv.get_friendly_name()]:
        if c.get_type_name()=="Add":
            for i in range(2):
                if c.input_value(i).get_node().get_friendly_name()!=conv.get_friendly_name():
                    b=const_of(c.input_value(i).get_node())
                    if b is not None: return np.asarray(b,np.float32).ravel()
    return None
n_orig=len(m.outputs); add=[]
for n in LAYERS: c=ops[n]; add+=[c.input_value(0),c.output(0)]
m.add_outputs(add); cm=core.compile_model(m,"CPU"); req=cm.create_infer_request()
in_names={[nm for nm in i.get_names()][0]:i for i in cm.inputs}; out_by={[nm for nm in o.get_names()][0]:o for o in cm.outputs[:n_orig]}
sp=np.fromfile(sys.argv[1],np.float32)[:16000*6]; rng=np.random.default_rng(1)
noise=np.convolve(rng.standard_normal(len(sp)).astype(np.float32),np.ones(4)/4,"same"); noise*=np.sqrt((sp**2).mean())/np.sqrt((noise**2).mean())/10**(5/20)
x=np.clip((sp+noise)[:len(sp)//2048*2048],-1,1)
states={n:np.zeros(list(i.shape),np.float32) for n,i in in_names.items() if n.startswith("inp_state")}
for step in range(min(10,len(x)//2048-1)+1):
    feed={in_names["input"]:x[step*2048:(step+1)*2048][None]}
    for n,v in states.items(): feed[in_names[n]]=v
    res=req.infer(feed)
    for n in list(states): states[n]=res[out_by[n.replace("inp_","out_")]]
for k,name in enumerate(LAYERS):
    X=res[cm.outputs[n_orig+2*k]]; Y=res[cm.outputs[n_orig+2*k+1]]; op=ops[name]
    W=const_of(op.input_value(1).get_node()).astype(np.float32); b=bias_of(op)
    if b is None: print(name,"no bias found"); continue
    F,C,KH,KW=W.shape; _,_,H,Wd=X.shape; Cp=(C+7)//8*8
    Xp=np.zeros((1,Cp,H,Wd),np.float32); Xp[:,:C]=X; Wp=np.zeros((F,Cp,KH,KW),np.float32); Wp[:,:C]=W
    Z=Y+b.reshape(1,-1,1,1); Z=np.where(Z>=0,Z,0.01*Z)                      # float reference: leaky(conv+bias)
    sx=2**14/np.abs(X).max(); wsum=np.abs(W).reshape(F,-1).sum(1).max()
    sw=min(32767/np.abs(W).max(), 2**29/(wsum*2**14)); so=2**14/np.abs(Z).max()
    bq=np.round(b*sx*sw).astype(np.int64)
    if np.abs(bq).max()>2**29: print(name,"bias too large for int32 budget"); continue
    xq=np.clip(np.round(Xp*sx),-32768,32767).astype(np.int16); wq=np.clip(np.round(Wp*sw),-32768,32767).astype(np.int16)
    xq.transpose(0,2,3,1).copy().tofile("ain.bin"); wq.transpose(0,2,3,1).copy().tofile("aw.bin"); bq.astype(np.int32).tofile("ab.bin")
    mm=so/(sx*sw)
    r=subprocess.run(["./gna_conv_act",str(H),str(Wd),str(Cp),str(F),"1","0","ain.bin","aw.bin","ab.bin","%.12g"%float(mm),str(int(max(-2**30,np.floor((Y+b.reshape(1,-1,1,1)).min()*sx*sw*1.1)))),"aout.bin"],capture_output=True,text=True,env={**os.environ,"LD_LIBRARY_PATH":LIB})
    if r.returncode: print(f"{name}: C={C}->{Cp} F={F}: GNA FAIL {r.stderr.strip()[:120]}"); continue
    OH,OW=Z.shape[2],Z.shape[3]
    o=np.fromfile("aout.bin",np.int16).reshape(OH,OW,F).transpose(2,0,1)[None].astype(np.float64)/so
    err=o-Z; snr=10*np.log10((Z.astype(np.float64)**2).mean()/max((err**2).mean(),1e-30))
    print(f"{name}: C={C}->{Cp} F={F} in {H}x{Wd}: fused bias+leakyReLU int16 SNR={snr:.1f} dB, max|z|={np.abs(Z).max():.2f}")
