import sys, numpy as np, torch, soundfile as sf, torchaudio.functional as aF
from scipy import signal
from train_bwe_v2 import Net
net=Net().cuda(); net.load_state_dict(torch.load(sys.argv[1] if len(sys.argv)>1 else 'bwe_student_v2.pt')); net.eval()
x,sr=sf.read(sys.argv[2] if len(sys.argv)>2 else 'test/hs_in_16k.wav',dtype='float32'); L=len(x)//8*8; x=x[:L]
with torch.no_grad(): hb=net(torch.from_numpy(x).view(1,1,-1).cuda()).squeeze().cpu().numpy().astype(np.float64)
SR=32000; z=np.zeros(2*L); z[::2]=hb*2.0
sh=signal.butter(8,8000,btype='high',fs=SR,output='sos'); hb32=signal.sosfilt(sh,z)
b32=aF.resample(torch.from_numpy(x),16000,SR).numpy().astype(np.float64)[:2*L]
edges=[500,1000,2000,4000,6000,8000,10000,12000,15000]
def bands(y):
    w=3200; k=len(y)//w; e=10*np.log10((b32[:k*w].reshape(k,w)**2).mean(1)+1e-14); sp=e>-45; m=np.repeat(sp,w); m=np.concatenate([m,np.zeros(len(y)-len(m),bool)])
    bl=[10*np.log10(np.mean(signal.sosfilt(signal.butter(4,[lo,hi],btype='band',fs=SR,output='sos'),y[m])**2)+1e-14) for lo,hi in zip(edges[:-1],edges[1:])]
    ref=np.mean(bl[0:3]); return [v-ref for v in bl]
print('hb alone peak %.1f dBFS, input peak %.1f dBFS'%(20*np.log10(np.abs(hb32).max()),20*np.log10(np.abs(b32).max())))
for g in (1.0,2.0,3.0):
    y=b32+g*hb32; print(f'gain {g}: peak {20*np.log10(np.abs(y).max()):6.1f} | rel-mid 4-6k..12-15k:',' '.join(f'{v:+4.0f}' for v in bands(y)[3:]))
    sf.write(f'test_out/hs_v2_g{int(g*100)}.wav',(y/max(1,np.abs(y).max()/0.98)).astype(np.float32),SR,'PCM_16')
print('his own GNA ref: 4-6k -9, 6-8k -14, 8-10k -14, 10-12k -19, 12-15k -23')
