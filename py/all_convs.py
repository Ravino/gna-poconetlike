# usage: all_convs.py wav.f32   (cwd has m.xml/m.bin and gna_conv_act; GNA_LIB selects libgna)
# Runs EVERY Convolution of the Intel noise-suppression model on GNA (int16, bias, identity PWL) on real
# activations (speech + 5 dB noise), prints per-layer shape, GNA time, SNR vs float, and totals.
import openvino as ov, numpy as np, subprocess, sys, os, collections, math
LIB=os.environ.get("GNA_LIB","/usr/local/lib")
core=ov.Core(); m=core.read_model("m.xml","m.bin"); ops={op.get_friendly_name():op for op in m.get_ordered_ops()}
convs=[op for op in m.get_ordered_ops() if op.get_type_name()=="Convolution"]
cons=collections.defaultdict(list)
for op in m.get_ordered_ops():
    for i in range(op.get_input_size()): cons[op.input_value(i).get_node().get_friendly_name()].append(op)
def const_of(node):
    while node.get_type_name() in ("Convert","Reshape","Squeeze","Unsqueeze"): node=node.input_value(0).get_node()
    return node.get_data() if node.get_type_name()=="Constant" else None
def bias_of(conv):
    for c in cons[conv.get_friendly_name()]:
        if c.get_type_name()=="Add":
            for i in range(2):
                o=c.input_value(i).get_node()
                if o.get_friendly_name()!=conv.get_friendly_name():
                    b=const_of(o)
                    if b is not None: return np.asarray(b,np.float32).ravel()
    return None
n_orig=len(m.outputs); add=[]
for c in convs: add+=[c.input_value(0),c.output(0)]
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
tot_us=0.0; tot_mac=0; ok=0; snrs=[]; fails=[]
print(f"{'layer':26s} {'k':>5s} {'C->F':>9s} {'in HxW':>9s} {'out':>9s} {'MMAC':>7s} {'GNA us':>8s} {'SNR dB':>7s}")
for k,c in enumerate(convs):
    name=c.get_friendly_name(); X=res[cm.outputs[n_orig+2*k]]; Y=res[cm.outputs[n_orig+2*k+1]]
    W=const_of(c.input_value(1).get_node()).astype(np.float32); b=bias_of(c)
    if b is None or len(b)!=W.shape[0]: b=np.zeros(W.shape[0],np.float32)
    F,C,KH,KW=W.shape; N_,_,H,Wd=X.shape; a=c.get_attributes(); SH,SW=a["strides"]; PH,PW=a["pads_begin"]
    Cp=(C+7)//8*8
    Xp=np.zeros((1,Cp,H,Wd),np.float32); Xp[:,:C]=X; Wp=np.zeros((F,Cp,KH,KW),np.float32); Wp[:,:C]=W
    Z=Y+b.reshape(1,-1,1,1)
    OH,OW=Z.shape[2],Z.shape[3]; mmac=OH*OW*F*C*KH*KW/1e6
    sx=2**14/np.abs(X).max(); wsum=np.abs(W).reshape(F,-1).sum(1).max()
    sw=min(32767/np.abs(W).max(), 2**29/(wsum*2**14)); so=2**14/np.abs(Z).max(); bq=np.round(b*sx*sw)
    if np.abs(bq).max()>2**29: print(f"{name:26s} bias too large"); fails.append(name); continue
    xq=np.clip(np.round(Xp*sx),-32768,32767).astype(np.int16); wq=np.clip(np.round(Wp*sw),-32768,32767).astype(np.int16)
    xq.transpose(0,2,3,1).copy().tofile("ain.bin"); wq.transpose(0,2,3,1).copy().tofile("aw.bin"); bq.astype(np.int32).tofile("ab.bin")
    mm=so/(sx*sw); accmin=int(max(-2**30,math.floor(Z.min()*sx*sw*1.1)))
    env={**os.environ,"LD_LIBRARY_PATH":LIB,"KH":str(KH),"KW":str(KW),"SH":str(SH),"SW":str(SW),"NEG":"1.0","ITERS":"10"}
    r=subprocess.run(["./gna_conv_act",str(H),str(Wd),str(Cp),str(F),str(PH),str(PW),"ain.bin","aw.bin","ab.bin","%.12g"%mm,str(min(accmin,-4)),"aout.bin"],capture_output=True,text=True,env=env)
    shape=f"{C}->{F}"
    if r.returncode:
        print(f"{name:26s} {KH}x{KW:<3d} {shape:>9s} {H:>4d}x{Wd:<4d} {OH:>4d}x{OW:<4d} {mmac:7.1f} GNA FAIL {r.stderr.strip()[:70]}"); fails.append(name); continue
    us=float(r.stderr.split("time_us")[1].split()[0]) if "time_us" in r.stderr else float("nan")
    o=np.fromfile("aout.bin",np.int16).reshape(OH,OW,F).transpose(2,0,1)[None].astype(np.float64)/so
    err=o-Z; snr=10*np.log10((Z.astype(np.float64)**2).mean()/max((err**2).mean(),1e-30))
    tot_us+=us; tot_mac+=mmac; ok+=1; snrs.append(snr)
    print(f"{name:26s} {KH}x{KW:<3d} {shape:>9s} {H:>4d}x{Wd:<4d} {OH:>4d}x{OW:<4d} {mmac:7.1f} {us:8.0f} {snr:7.1f}")
tm=sum(1 for c in convs)
print(f"\nrun on GNA: {ok}/{tm} convs, failed {len(fails)}: {fails[:6]}")
if ok: print(f"total GNA time {tot_us/1000:.1f} ms for {tot_mac:.0f} MMAC ({tot_mac/(tot_us/1e6)/1000:.1f} GMAC/s); SNR min/median/max {min(snrs):.1f}/{np.median(snrs):.1f}/{max(snrs):.1f} dB")
