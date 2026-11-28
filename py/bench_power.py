import numpy as np, subprocess, time, os, resource, openvino as ov
import openvino.opset13 as ops
RAPL="/sys/class/powercap/intel-rapl:0/energy_uj"
def energy(): return int(subprocess.run(["sudo","-n","cat",RAPL],capture_output=True,text=True).stdout)
def power_during(fn):
    e0=energy(); t0=time.time(); r=fn(); dt=time.time()-t0; e1=energy(); return r,(e1-e0)/1e6/dt,dt
def idle(s): time.sleep(s)
LAY=[("Conv_2030 64->32 129x18",64,129,18,32),("Conv_1754 128->64 64x10",128,64,10,64),("Conv_1230 512->256 16x4",512,16,4,256)]
core=ov.Core(); T=8
out=[]
for name,C,H,W,F in LAY:
    rng=np.random.default_rng(0)
    rng.integers(-1000,1000,(1,H,W,C),dtype=np.int16).tofile("b_in.bin"); rng.integers(-1000,1000,(F,3,3,C),dtype=np.int16).tofile("b_w.bin")
    # baseline
    _,pw_idle,_=power_during(lambda: idle(5))
    def g():
        r=subprocess.run(["./gna_bench",str(H),str(W),str(C),str(F),"1","0","b_in.bin","b_w.bin",str(T)],capture_output=True,text=True,env={**os.environ,"LD_LIBRARY_PATH":"/usr/local/lib"}); return r.stdout.strip()+r.stderr.strip()
    gres,pw_gna,dt=power_during(g)
    iters=int(gres.split("iters=")[1].split()[0]) if "iters=" in gres else 0
    _,pw_idle2,_=power_during(lambda: idle(5))
    # CPU fp32 OpenVINO conv
    x=ops.parameter([1,C,H,W],np.float32,name="x"); w=ops.constant(rng.standard_normal((F,C,3,3)).astype(np.float32)*0.05)
    cv=ops.convolution(x,w,[1,1],[1,0],[1,0],[1,1]); mdl=ov.Model([cv],[x])
    cm=core.compile_model(mdl,"CPU",{"PERFORMANCE_HINT":"LATENCY"}); rq=cm.create_infer_request(); xin=rng.standard_normal((1,C,H,W)).astype(np.float32)
    def c():
        n=0; r0=resource.getrusage(resource.RUSAGE_SELF); t0=time.time()
        while time.time()-t0<T: rq.infer({0:xin}); n+=1
        r1=resource.getrusage(resource.RUSAGE_SELF); cpu=(r1.ru_utime+r1.ru_stime)-(r0.ru_utime+r0.ru_stime); return n,cpu
    (n,cpu),pw_cpu,dtc=power_during(c)
    base=(pw_idle+pw_idle2)/2
    macs=H*W*F*C*9  # approx (output W=W-2) fine for relative
    print(f"{name}: idle~{base:.1f} W | GNA: {iters/dt:.0f} it/s ({dt/iters*1e6:.0f} us/it), pkg {pw_gna:.1f} W (+{pw_gna-base:.1f}), {gres.split('cpu_util=')[1] if 'cpu_util=' in gres else ''} | CPU fp32: {n/dtc:.0f} it/s ({dtc/n*1e6:.0f} us/it), pkg {pw_cpu:.1f} W (+{pw_cpu-base:.1f}), cpu_time/wall {cpu/dtc*100:.0f}%",flush=True)
print("DONE",flush=True)
