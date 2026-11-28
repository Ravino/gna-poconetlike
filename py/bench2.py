import numpy as np, subprocess, time, os, statistics as st, openvino as ov
import openvino.opset13 as ops
RAPL="/sys/class/powercap/intel-rapl:0/energy_uj"
def energy(): return int(subprocess.run(["sudo","-n","cat",RAPL],capture_output=True,text=True).stdout)
def meas(fn):
    e0=energy(); t0=time.time(); r=fn(); dt=time.time()-t0; e1=energy(); return r,(e1-e0)/1e6/dt,dt
LAY=[("Conv_2030 64->32 129x18",64,129,18,32),("Conv_1754 128->64 64x10",128,64,10,64)]
core=ov.Core(); T=6; ROUNDS=5
for name,C,H,W,F in LAY:
    rng=np.random.default_rng(0)
    rng.integers(-1000,1000,(1,H,W,C),dtype=np.int16).tofile("b_in.bin"); rng.integers(-1000,1000,(F,3,3,C),dtype=np.int16).tofile("b_w.bin")
    x=ops.parameter([1,C,H,W],np.float32,name="x"); w=ops.constant(rng.standard_normal((F,C,3,3)).astype(np.float32)*0.05)
    mdl=ov.Model([ops.convolution(x,w,[1,1],[1,0],[1,0],[1,1])],[x]); xin=rng.standard_normal((1,C,H,W)).astype(np.float32)
    def mk(th):
        cm=core.compile_model(mdl,"CPU",{"PERFORMANCE_HINT":"LATENCY","INFERENCE_NUM_THREADS":th} if th else {"PERFORMANCE_HINT":"LATENCY"}); rq=cm.create_infer_request(); return rq
    rq1=mk(1); rqn=mk(0)
    def cpu(rq):
        def f():
            n=0; t0=time.time()
            while time.time()-t0<T: rq.infer({0:xin}); n+=1
            return n
        return f
    def gna():
        r=subprocess.run(["./gna_bench",str(H),str(W),str(C),str(F),"1","0","b_in.bin","b_w.bin",str(T)],capture_output=True,text=True,env={**os.environ,"LD_LIBRARY_PATH":"/usr/local/lib"}); return int(r.stdout.split("iters=")[1].split()[0])
    res={"idle":[],"gna":[],"cpu1":[],"cpuN":[]}
    for k in range(ROUNDS):
        for mode,fn in (("idle",lambda: (time.sleep(T),0)[1]),("gna",gna),("idle",lambda: (time.sleep(T),0)[1]),("cpu1",cpu(rq1)),("idle",lambda: (time.sleep(T),0)[1]),("cpuN",cpu(rqn))):
            n,p,dt=meas(fn); res[mode].append((p,n/dt if n else 0,dt))
    base=st.median(p for p,_,_ in res["idle"])
    out=[f"{name}: idle median {base:.1f} W"]
    for mode in ("gna","cpu1","cpuN"):
        p=st.median(x[0] for x in res[mode]); r=st.median(x[1] for x in res[mode])
        out.append(f"  {mode}: {r:.0f} it/s ({1e6/r:.0f} us/it), pkg {p:.1f} W (+{p-base:.1f} W), energy/inference ~{max(p-base,0)/r*1000:.2f} mJ")
    print("\n".join(out),flush=True)
print("DONE",flush=True)
