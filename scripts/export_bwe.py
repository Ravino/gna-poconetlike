# usage: export_bwe.py net.pt out_dir   -> out_dir/bwe.txt (layer table) + out_dir/bwe.bin (int16 weights, float scales, float biases) and a fake-quant accuracy report
import sys, os, struct, numpy as np, torch, soundfile as sf, torchaudio.functional as aF, torch.nn.functional as F
from scipy import signal
from train_bwe_v2 import Net
net=Net().cuda().eval(); net.load_state_dict(torch.load(sys.argv[1])); out=sys.argv[2]; os.makedirs(out,exist_ok=True)
names=['e0','e1','e2','e3','e4','e5','e6','pc','sc','out']
# calibration signals: 16 kHz, low-passed 7 kHz voice
def lp16(p,sec=None):
    y,sr=sf.read(p,dtype='float32',frames=int(sec*48000) if sec else -1); y=y if y.ndim==1 else y.mean(1); y=aF.resample(torch.from_numpy(y),sr,16000).numpy()
    return y
sig=[lp16('test/hs_in_16k.wav')]
y=lp16('@NSPORT@/data/scarlett/call_gna.wav',600); sos=signal.butter(8,7000,btype='low',fs=16000*1.0001,output='sos') if False else None
sig.append(y)
def run(x, hook=None):
    a=lambda t: F.leaky_relu(t,0.2)
    mods={n:getattr(net,n) for n in names}
    def conv(n,t):
        if hook: hook(n,t)
        return mods[n](t)
    e0=a(conv('e0',x)); h=a(conv('e1',e0)); h=a(conv('e2',h)); h=a(conv('e3',h)); h=a(conv('e4',h)); h=a(conv('e5',h)); h=a(conv('e6',h))
    m=a(conv('sc',e0))+F.interpolate(a(conv('pc',h)),scale_factor=8,mode='nearest')
    return conv('out',m)
mx={n:0.0 for n in names}; allv={n:[] for n in names}
with torch.no_grad():
    for s in sig:
        for gdb in (-6,0,6):
            L=min(len(s),16000*60)//8*8; x=torch.from_numpy(s[:L]*10**(gdb/20)).view(1,1,-1).cuda()
            run(x,lambda n,t: allv[n].append(t.abs().flatten()[::7].cpu().numpy()))
sx={}
for n in names:
    v=np.concatenate(allv[n]); p=np.percentile(v,float(os.environ.get('PCT','99.99'))); sx[n]=float(os.environ.get('ACT','6000'))/max(p,1e-6)
TARGETW=float(os.environ.get('WGT','6000'))
lines=[]; blob=bytearray(); W={}
for n in names:
    c=getattr(net,n); w=c.weight.detach().cpu().numpy().astype(np.float64); b=c.bias.detach().cpu().numpy().astype(np.float64)   # F,C,K
    F_,C,K=w.shape; sw=TARGETW/np.maximum(np.abs(w).reshape(F_,-1).max(1),1e-9); q=np.rint(w*sw[:,None,None]).astype(np.int16)
    Cp=((C+7)//8)*8; wp=np.zeros((F_,1,K,Cp),np.int16); wp[:,0,:,:C]=q.transpose(0,2,1)   # F,KH=1,KW,Cp (NHWC for GNA)
    swf=(sw*sx[n]).astype(np.float32); sxc=np.full(Cp,sx[n],np.float32)
    off=len(blob); blob+=wp.tobytes(); blob+=sxc.tobytes(); blob+=swf.tobytes(); blob+=b.astype(np.float32).tobytes()
    lines.append(f"{n} {C} {Cp} {F_} {K} {c.stride[0]} {c.padding[0]} {off}"); W[n]=(q,sw,sx[n],b)
open(os.path.join(out,'bwe.bin'),'wb').write(bytes(blob)); open(os.path.join(out,'bwe.txt'),'w').write("\n".join(lines)+"\n")
# fake-quant forward (same math as the GNA: int16 act*weights, int32 accumulate, dequant, float bias)
def fq_conv(n,t):
    q,sw,sxn,b=W[n]; c=getattr(net,n); xq=torch.clamp(torch.round(t*sxn),-32768,32767)
    wq=torch.from_numpy(q.astype(np.float64)).float().cuda()
    acc=F.conv1d(xq.double(),wq.double(),stride=c.stride[0],padding=c.padding[0])
    if acc.abs().max()>2**31-1: print("  !! int32 overflow in",n,"x%.2f"%(float(acc.abs().max())/2**31)); acc=torch.clamp(acc,-2**31,2**31-1)
    y=acc/torch.from_numpy(sw*sxn).view(1,-1,1).cuda()
    return (y+torch.from_numpy(b).view(1,-1,1).cuda()).float()
def fq_run(x):
    a=lambda t: F.leaky_relu(t,0.2)
    e0=a(fq_conv('e0',x)); h=a(fq_conv('e1',e0)); h=a(fq_conv('e2',h)); h=a(fq_conv('e3',h)); h=a(fq_conv('e4',h)); h=a(fq_conv('e5',h)); h=a(fq_conv('e6',h))
    m=a(fq_conv('sc',e0))+F.interpolate(a(fq_conv('pc',h)),scale_factor=8,mode='nearest'); return fq_conv('out',m)
with torch.no_grad():
    for name,s in (('headset',sig[0]),('call (his Scarlett voice)',sig[1][:16000*60])):
        L=len(s)//8*8; x=torch.from_numpy(s[:L]).view(1,1,-1).cuda(); a=run(x); b=fq_run(x)
        err=(a-b).pow(2).mean().sqrt()/a.pow(2).mean().sqrt(); print(f'{name}: hb float vs int16-GNA relative RMS error {float(err)*100:.2f}% (SNR {-20*np.log10(float(err)+1e-12):.1f} dB)')
print('written',out)
