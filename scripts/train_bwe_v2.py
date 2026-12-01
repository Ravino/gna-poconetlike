# usage: train_bwe_v2.py STEPS [full-band.wav ...]   (default data/bwe/*.wav)
# GNA-friendly high-band student (v2): centered convs (symmetric padding), strides instead of dilation, nearest upsample, no recurrent layers.
# Input: voice low-passed at 7 kHz at 16 kHz sampling. Output: the 8..16 kHz band as an inverted base-band signal at 16 kHz (hb32[::2], alias-free because the band is 8..16 kHz).
import os, sys, time, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, soundfile as sf, torchaudio.functional as aF
from scipy import signal
ROOT=os.environ.get('NSPORT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
torch.manual_seed(0); np.random.seed(0)
SR32=32000; dev='cuda'
def load(p):
    y,sr=sf.read(p,dtype='float32'); y=y if y.ndim==1 else y.mean(1); t=torch.from_numpy(y)
    return aF.resample(t,sr,SR32).numpy() if sr!=SR32 else y
def speech_frames(y,thr=-48.0,w=3200):
    k=len(y)//w; e=10*np.log10((y[:k*w].reshape(k,w)**2).mean(1)+1e-12); return e>thr
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        def c(ci,co,k,st=1): return nn.Conv1d(ci,co,k,stride=st,padding=(k-1)//2)
        s.e0=c(1,24,9); s.e1=c(24,32,9,2); s.e2=c(32,48,9,2); s.e3=c(48,48,9,2); s.e4=c(48,48,9); s.e5=c(48,48,9); s.e6=c(48,48,9)
        s.pc=c(48,24,1); s.sc=c(24,24,5); s.out=c(24,1,9)
    def forward(s,x):
        a=lambda t: F.leaky_relu(t,0.2)
        e0=a(s.e0(x)); h=a(s.e1(e0)); h=a(s.e2(h)); h=a(s.e3(h)); h=a(s.e4(h)); h=a(s.e5(h)); h=a(s.e6(h))
        m=a(s.sc(e0))+F.interpolate(a(s.pc(h)),scale_factor=8,mode='nearest')
        return s.out(m)
if __name__=='__main__':
    srcs=sys.argv[2:] or sorted(glob.glob(os.path.join(ROOT,'data','bwe','*.wav')))   # full-band recordings of the speaker (denoised)
    segs=[]; total=0
    for p in srcs:
        try: y=load(p)
        except Exception as e: print('skip',p,e); continue
        m=speech_frames(y); w=3200; k=len(m); i=0
        while i<k:
            if m[i]:
                j=i
                while j<k and m[j]: j+=1
                if (j-i)*w>=SR32: segs.append(y[i*w:j*w]); total+=(j-i)*w
                i=j
            else: i+=1
    nval=max(1,int(len(segs)*0.1)); val=segs[-nval:]; tr=segs[:-nval]; print('train segs',len(tr),'val',len(val),'min %.1f'%(sum(map(len,tr))/SR32/60),flush=True)
    sl=signal.butter(8,7000,btype='low',fs=SR32,output='sos'); sh=signal.butter(8,8000,btype='high',fs=SR32,output='sos')
    def prep(S): return [(signal.sosfiltfilt(sl,s)[::2].astype(np.float32), signal.sosfiltfilt(sh,s)[::2].astype(np.float32)) for s in S]
    trp=prep(tr); vap=prep(val); print('prep done',flush=True)
    net=Net().to(dev); npar=sum(p.numel() for p in net.parameters()); print('params',npar,flush=True)
    def stft_mag(x,n): return torch.stft(x,n,n//4,window=torch.hann_window(n,device=x.device),return_complex=True).abs()
    def loss_fn(y,t):
        l=0
        for n in (128,256,512): l=l+F.l1_loss(torch.log(stft_mag(y,n)+1e-5),torch.log(stft_mag(t,n)+1e-5))
        l=l/3; e=0
        for win in (32,128):
            a=torch.sqrt(F.avg_pool1d(y.unsqueeze(1)**2,win,win)+1e-9); b=torch.sqrt(F.avg_pool1d(t.unsqueeze(1)**2,win,win)+1e-9); e=e+F.l1_loss(torch.log(a),torch.log(b))
        return l+e/2
    def batch(P,B=16,L=16000):
        xs=[];ts=[]
        for _ in range(B):
            lo,hi=P[np.random.randint(len(P))]; i=np.random.randint(0,max(1,len(lo)-L)); a=lo[i:i+L]; b=hi[i:i+L]
            if len(a)<L: a=np.pad(a,(0,L-len(a))); b=np.pad(b,(0,L-len(b)))
            g=10**(np.random.uniform(-6,6)/20); xs.append(a*g); ts.append(b*g)
        return torch.from_numpy(np.stack(xs)).unsqueeze(1).to(dev), torch.from_numpy(np.stack(ts)).to(dev)
    STEPS=int(sys.argv[1]); opt=torch.optim.AdamW(net.parameters(),2e-3); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS); t0=time.time()
    def evaluate():
        net.eval(); ls=[]
        with torch.no_grad():
            for lo,hi in vap[:20]:
                L=min(len(lo),16000*10)//8*8; x=torch.from_numpy(lo[:L]).view(1,1,-1).to(dev); t=torch.from_numpy(hi[:L]).view(1,-1).to(dev); ls.append(loss_fn(net(x).squeeze(1),t).item())
        net.train(); return float(np.mean(ls))
    for st in range(1,STEPS+1):
        x,t=batch(trp); y=net(x).squeeze(1); loss=loss_fn(y,t); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); sched.step()
        if st%100==0: print(f'step {st} loss {loss.item():.3f} t={time.time()-t0:.0f}s',flush=True)
        if st%500==0 or st==STEPS: print(f'  VAL loss {evaluate():.3f}',flush=True); torch.save(net.state_dict(),'bwe_student_v2.pt')
    print('done')
