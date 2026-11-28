# Takes the first file of 6 different speakers from Mini LibriSpeech dev-clean-2 (openslr.org/31, CC BY 4.0),
# converts to 16 kHz mono float32 raw into data/speech/s_<speaker>.f32 (needs ffmpeg). Streams only the archive head.
import subprocess, tarfile, os, sys
root=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","speech"); os.makedirs(root,exist_ok=True)
cmd=["curl","-sS"]+(["-x",os.environ["PROXY"]] if os.environ.get("PROXY") else [])+["https://www.openslr.org/resources/31/dev-clean-2.tar.gz"]
p=subprocess.Popen(cmd,stdout=subprocess.PIPE); t=tarfile.open(fileobj=p.stdout,mode="r|gz"); seen=set()
for m in t:
    if m.name.endswith(".flac"):
        spk=m.name.split("/")[2]
        if spk in seen: continue
        seen.add(spk); flac=os.path.join(root,f"s_{spk}.flac"); open(flac,"wb").write(t.extractfile(m).read())
        subprocess.run(["ffmpeg","-loglevel","error","-y","-i",flac,"-ar","16000","-ac","1","-f","f32le",flac[:-5]+".f32"],check=True); os.remove(flac)
        if len(seen)>=6: break
p.kill(); print("speakers:",sorted(seen))
