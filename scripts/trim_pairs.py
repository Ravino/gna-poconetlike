#!/usr/bin/env python3
# usage: trim_pairs.py [--keep]   (run with the openvino venv python: needs numpy, openvino)
# Turns the continuous pair recordings from pipewire/lab/pair-rec.sh (data/pairs/scarlett_*.flac + headset_*.flac) into speech-only training data:
# Silero VAD on the Scarlett track, speech runs padded by 0.5 s, gaps shorter than 1.5 s merged; both tracks are cut at the same times
# (so the pair stays aligned) into data/voice/. The original segment pair is deleted unless --keep is given. The newest segment is skipped (still being written).
import os, sys, glob, subprocess, numpy as np, openvino as ov
ROOT=os.environ.get('NSPORT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); P=os.path.join(ROOT,'data','pairs'); O=os.path.join(ROOT,'data','voice')
VAD=os.path.join(ROOT,'models','silero_vad.onnx'); os.makedirs(O,exist_ok=True); keep='--keep' in sys.argv
m=ov.Core().compile_model(ov.Core().read_model(VAD),'CPU')
def load16(p): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',p,'-f','f32le','-ac','1','-ar','16000','-'],capture_output=True).stdout,dtype=np.float32)
def vad(x):
    st=np.zeros((2,1,128),np.float32); ctx=np.zeros(64,np.float32); out=[]
    for i in range(0,len(x)-511,512):
        r=m({'input':np.concatenate([ctx,x[i:i+512]])[None].astype(np.float32),'state':st,'sr':np.array(16000,np.int64)}); ctx=x[i+448:i+512]; out.append(float(r[0][0,0])); st=r[1]
    return np.array(out)
def runs(P_,thr=0.5,pad=0.5,gap=1.5,win=0.032):
    s=P_>=thr; r=[]; i=0
    while i<len(s):
        if s[i]:
            j=i
            while j<len(s) and s[j]: j+=1
            r.append([max(0,i*win-pad),j*win+pad]); i=j
        else: i+=1
    out=[]
    for a,b in r:
        if out and a-out[-1][1]<gap: out[-1][1]=b
        else: out.append([a,b])
    return [(a,b) for a,b in out if b-a>=1.0]
segs=sorted(glob.glob(os.path.join(P,'scarlett_*.flac')))
segs=segs[:-1] if len(segs)>1 else []     # newest one is still being written
tot=0; kept=0
for sc in segs:
    hs=sc.replace('scarlett_','headset_')
    if not os.path.exists(hs): continue
    x=load16(sc); R=runs(vad(x)); base=os.path.basename(sc)[len('scarlett_'):-5]; n=0
    for a,b in R:
        for src,tag in ((sc,'scarlett'),(hs,'headset')):
            subprocess.run(['ffmpeg','-v','error','-y','-ss','%.3f'%a,'-to','%.3f'%b,'-i',src,'-c:a','flac',os.path.join(O,f'{tag}_{base}_{n:03d}.flac')],check=True)
        n+=1; kept+=b-a
    tot+=len(x)/16000; print(f'{base}: {len(x)/16000:.0f} s -> {n} speech runs, {sum(b-a for a,b in R):.0f} s'); 
    if not keep: os.remove(sc); os.remove(hs)
print(f'total {tot/60:.1f} min in, {kept/60:.1f} min of speech kept in {O}')
