// nspipe: C++ runtime for the Intel noise-suppression model split into CPU segments (OpenVINO) and GNA convolutions.
//   nspipe hybrid <bundle_dir> <in.f32> <out.f32> [threads] [paced_seconds]
//   nspipe float  <m.xml> <in.f32> <out.f32> [threads] [paced_seconds]       (whole model on the CPU, same frame loop)
// Input: raw float32 16 kHz mono, processed in frames of 2048 samples (128 ms). Prints median per-frame times.
// In paced mode frames are repeated at the real-time rate (one per 128 ms) between the PACED_START / PACED_END markers.
#include <openvino/openvino.hpp>
#include "gna2-api.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using clk = std::chrono::steady_clock;
static double now_ms(){ return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count(); }
static std::vector<char> rdfile(const std::string& p){ std::ifstream f(p, std::ios::binary); if(!f){ fprintf(stderr,"cannot open %s\n",p.c_str()); exit(1);} return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); }
static float* falloc(size_t bytes){ void* p=nullptr; if(posix_memalign(&p,64,bytes+64)) exit(1); memset(p,0,bytes+64); return (float*)p; }
static void* gna_alloc_cb(uint32_t n){ return malloc(n); }
static void chk(Gna2Status s,const char* w){ if(s!=Gna2StatusSuccess){ char m[512]; Gna2StatusGetMessage(s,m,sizeof m); fprintf(stderr,"GNA FAIL %s: %s\n",w,m); exit(2);} }

struct Tens { std::vector<size_t> shape; size_t n=1; ov::element::Type et=ov::element::f32; float* p=nullptr; size_t bytes() const { return n*et.size(); } };
struct Seg { int id; std::string xml; std::vector<int> in,out; ov::InferRequest rq; };
struct GnaL {
  int k,tin,tout,H,W,Cp,C,F,KH,KW,SH,SW,PH,PW,OH,OW; size_t off;
  std::vector<float> sxc,swf; void* mem=nullptr; int16_t* in=nullptr; int32_t* out=nullptr; uint32_t cfg=0,model=0;
  Gna2Operation op{}; Gna2Tensor tin_,tout_,tw,tb,tact; Gna2Shape stride,pad; void** params=nullptr; double us=0;
  void build(const int16_t* w){
    OH=(H+2*PH-KH)/SH+1; OW=(W+2*PW-KW)/SW+1; size_t nin=(size_t)H*W*Cp, nout=(size_t)OH*OW*F, nw=(size_t)F*KH*KW*Cp;
    uint32_t sIn=Gna2RoundUpTo64(nin*2), sOut=Gna2RoundUpTo64(nout*4), sW=Gna2RoundUpTo64(nw*2), sB=Gna2RoundUpTo64(F*4);
    uint32_t rw=Gna2RoundUp(sIn+sOut,0x1000), req=rw+sW+sB+4096, got; chk(Gna2MemoryAlloc(req,&got,&mem),"alloc");
    uint8_t* p=(uint8_t*)mem; in=(int16_t*)p; p+=sIn; out=(int32_t*)p; memset(out,0,sOut); memset(in,0,sIn); p=(uint8_t*)mem+rw;
    int16_t* pw=(int16_t*)p; memcpy(pw,w,nw*2); p+=sW; int32_t* pb=(int32_t*)p; memset(pb,0,F*4);
    tin_=Gna2TensorInit4D(1,H,W,Cp,Gna2DataTypeInt16,in); tout_=Gna2TensorInit4D(1,OH,OW,F,Gna2DataTypeInt32,out);
    tw=Gna2TensorInit4D(F,KH,KW,Cp,Gna2DataTypeInt16,pw); tb=Gna2TensorInit1D(F,Gna2DataTypeInt32,pb); tact=Gna2TensorInitDisabled();
    stride=Gna2ShapeInit2D(SH,SW); pad=Gna2ShapeInit2D(PH,PW);
    chk(Gna2OperationInitConvolution(&op,gna_alloc_cb,&tin_,&tout_,&tw,&tb,&tact,&stride,nullptr),"initconv");
    params=(void**)malloc(sizeof(void*)*6); for(int i=0;i<6;i++) params[i]=nullptr; params[0]=&stride; params[5]=&pad; op.NumberOfParameters=6; op.Parameters=params;
    Gna2Model m{1,&op}; chk(Gna2ModelCreate(0,&m,&model),"model"); chk(Gna2RequestConfigCreate(model,&cfg),"cfg");
    Gna2RequestConfigSetOperandBuffer(cfg,0,0,in); Gna2RequestConfigSetOperandBuffer(cfg,0,1,out);
    chk(Gna2RequestConfigSetAccelerationMode(cfg,Gna2AccelerationModeHardware),"accel"); }
  void run(const float* x, float* y){
    const int HW=H*W; for(int c=0;c<C;c++){ const float sc=sxc[c]; const float* s=x+(size_t)c*HW; int16_t* d=in+c;
      for(int i=0;i<HW;i++){ float v=std::nearbyintf(s[i]*sc); v=v>32767.f?32767.f:(v<-32768.f?-32768.f:v); d[(size_t)i*Cp]=(int16_t)v; } }
    double t0=now_ms(); uint32_t rid; chk(Gna2RequestEnqueue(cfg,&rid),"enq"); chk(Gna2RequestWait(rid,30000),"wait"); us=(now_ms()-t0)*1e3;
    const int OHW=OH*OW; for(int f=0;f<F;f++){ const float inv=1.f/swf[f]; float* d=y+(size_t)f*OHW; const int32_t* s=out+f; for(int p=0;p<OHW;p++) d[p]=(float)s[(size_t)p*F]*inv; } }
};
static void report(const char* name,std::vector<double> v){ std::sort(v.begin(),v.end()); printf("%s: median %.2f ms, p95 %.2f ms, max %.2f ms\n",name,v[v.size()/2],v[(size_t)(v.size()*0.95)],v.back()); }
static std::vector<float> load_f32(const char* p){ auto b=rdfile(p); std::vector<float> v(b.size()/4); memcpy(v.data(),b.data(),v.size()*4); return v; }
static const double FRAME_MS=128.0;

int main(int argc,char** argv){
  if(argc<5){ fprintf(stderr,"usage: nspipe hybrid|float <bundle_dir|m.xml> in.f32 out.f32 [threads] [paced_seconds]\n"); return 1; }
  std::string mode=argv[1], path=argv[2]; int threads=argc>5?atoi(argv[5]):0; double paced=argc>6?atof(argv[6]):0;
  auto xin=load_f32(argv[3]); int nframes=xin.size()/2048; ov::Core core; ov::AnyMap cfg; if(threads>0) cfg[ov::inference_num_threads.name()]=threads;
  std::vector<float> yout((size_t)nframes*2048);
  std::vector<double> t_frame, t_cpu, t_gna;
  if(mode=="float"){
    auto model=core.read_model(path); auto cm=core.compile_model(model,"CPU",cfg); auto rq=cm.create_infer_request();
    std::vector<Tens> ti(model->inputs().size()), to(model->outputs().size()); int in_x=-1, out_y=-1; std::vector<std::pair<int,int>> st;
    for(size_t i=0;i<ti.size();i++){ auto sh=model->input(i).get_shape(); ti[i].shape.assign(sh.begin(),sh.end()); ti[i].n=ov::shape_size(sh); ti[i].p=falloc(ti[i].n*4); rq.set_input_tensor(i,ov::Tensor(ov::element::f32,sh,ti[i].p)); if(model->input(i).get_any_name()=="input") in_x=i; }
    for(size_t j=0;j<to.size();j++){ auto sh=model->output(j).get_shape(); to[j].n=ov::shape_size(sh); to[j].p=falloc(to[j].n*4); rq.set_output_tensor(j,ov::Tensor(ov::element::f32,sh,to[j].p)); if(model->output(j).get_any_name()=="output") out_y=j; }
    for(size_t i=0;i<ti.size();i++){ std::string n=model->input(i).get_any_name(); if(n.rfind("inp_state",0)==0){ std::string on=n; on.replace(0,4,"out_"); for(size_t j=0;j<to.size();j++) if(model->output(j).get_any_name()==on) st.push_back({(int)i,(int)j}); } }
    auto frame=[&](const float* x,float* y){ memcpy(ti[in_x].p,x,2048*4); rq.infer(); memcpy(y,to[out_y].p,2048*4); for(auto&pr:st) memcpy(ti[pr.first].p,to[pr.second].p,ti[pr.first].n*4); };
    for(int f=0;f<nframes;f++){ double t0=now_ms(); frame(&xin[(size_t)f*2048],&yout[(size_t)f*2048]); t_frame.push_back(now_ms()-t0); }
    if(paced>0){ for(auto&pr:st) memset(ti[pr.first].p,0,ti[pr.first].n*4); std::vector<float> tmp(2048); printf("PACED_START\n"); fflush(stdout); double t0=now_ms(); long k=0;
      while(now_ms()-t0<paced*1e3){ frame(&xin[(size_t)(k%nframes)*2048],tmp.data()); k++; double w=t0+k*FRAME_MS-now_ms(); if(w>0) std::this_thread::sleep_for(std::chrono::duration<double,std::milli>(w)); } printf("PACED_END %ld\n",k); fflush(stdout); }
  } else {
    // ---- parse bundle
    std::string dir=path; std::ifstream mf(dir+"/manifest.txt"); std::string line; std::map<int,Tens> T; std::vector<Seg> segs; std::vector<GnaL> gl; std::vector<std::pair<int,int>> sched; std::vector<std::pair<int,int>> states; int tinput=-1,toutput=-1;
    while(std::getline(mf,line)){ std::istringstream ss(line); std::string w; ss>>w;
      if(w=="INPUT") ss>>tinput; else if(w=="OUTPUT") ss>>toutput; else if(w=="STATE"){ int a,b; ss>>a>>b; states.push_back({a,b}); }
      else if(w=="T"){ int id,nd; std::string ty; ss>>id>>ty>>nd; Tens t; t.et=ov::element::Type(ty); for(int i=0;i<nd;i++){ size_t d; ss>>d; t.shape.push_back(d); t.n*=d; } t.p=falloc(t.bytes()); T[id]=t; }
      else if(w=="SEG"){ Seg s; int ni,no; ss>>s.id>>s.xml>>ni; s.in.resize(ni); for(auto&v:s.in) ss>>v; ss>>no; s.out.resize(no); for(auto&v:s.out) ss>>v; segs.push_back(s); }
      else if(w=="GNA"){ GnaL g; ss>>g.k>>g.tin>>g.tout>>g.H>>g.W>>g.Cp>>g.C>>g.F>>g.KH>>g.KW>>g.SH>>g.SW>>g.PH>>g.PW>>g.off; gl.push_back(g); }
      else if(w=="RUN"){ std::string kind; int v; ss>>kind>>v; sched.push_back({kind=="GNA"?0:1,v}); } }
    // ---- GNA layers
    auto blob=rdfile(dir+"/gna.bin"); { uint32_t n=0; chk(Gna2DeviceGetCount(&n),"count"); if(!n){ fprintf(stderr,"no GNA device\n"); return 2; } chk(Gna2DeviceOpen(0),"open"); }
    std::map<int,int> gidx; for(size_t i=0;i<gl.size();i++){ auto& g=gl[i]; const char* b=blob.data()+g.off; size_t nw=(size_t)g.F*g.KH*g.KW*g.Cp;
      g.sxc.assign((const float*)(b+nw*2),(const float*)(b+nw*2)+g.Cp); g.swf.assign((const float*)(b+nw*2+g.Cp*4),(const float*)(b+nw*2+g.Cp*4)+g.F); g.build((const int16_t*)b); gidx[g.k]=i; }
    // ---- CPU segments
    std::map<int,int> sidx; for(size_t i=0;i<segs.size();i++){ auto& s=segs[i]; auto model=core.read_model(dir+"/"+s.xml); auto cm=core.compile_model(model,"CPU",cfg); s.rq=cm.create_infer_request();
      for(size_t j=0;j<s.in.size();j++){ auto& t=T[s.in[j]]; s.rq.set_input_tensor(j,ov::Tensor(t.et,ov::Shape(t.shape.begin(),t.shape.end()),t.p)); }
      for(size_t j=0;j<s.out.size();j++){ auto& t=T[s.out[j]]; s.rq.set_output_tensor(j,ov::Tensor(t.et,ov::Shape(t.shape.begin(),t.shape.end()),t.p)); } sidx[s.id]=i; }
    auto frame=[&](const float* x,float* y,double* tc,double* tg){
      memcpy(T[tinput].p,x,2048*4); double c=0,g=0;
      for(auto& r:sched){ if(r.first==0){ auto& L=gl[gidx[r.second]]; double t0=now_ms(); L.run(T[L.tin].p,T[L.tout].p); g+=now_ms()-t0; }
        else { auto& s=segs[sidx[r.second]]; double t0=now_ms(); s.rq.infer(); c+=now_ms()-t0; } }
      memcpy(y,T[toutput].p,2048*4); for(auto& pr:states) memcpy(T[pr.first].p,T[pr.second].p,T[pr.first].bytes()); if(tc) *tc=c; if(tg) *tg=g; };
    for(int f=0;f<nframes;f++){ double c,g,t0=now_ms(); frame(&xin[(size_t)f*2048],&yout[(size_t)f*2048],&c,&g); t_frame.push_back(now_ms()-t0); t_cpu.push_back(c); t_gna.push_back(g); }
    if(paced>0){ for(auto&pr:states) memset(T[pr.first].p,0,T[pr.first].bytes()); std::vector<float> tmp(2048); printf("PACED_START\n"); fflush(stdout); double t0=now_ms(); long k=0;
      while(now_ms()-t0<paced*1e3){ frame(&xin[(size_t)(k%nframes)*2048],tmp.data(),nullptr,nullptr); k++; double w=t0+k*FRAME_MS-now_ms(); if(w>0) std::this_thread::sleep_for(std::chrono::duration<double,std::milli>(w)); } printf("PACED_END %ld\n",k); fflush(stdout); }
  }
  FILE* fo=fopen(argv[4],"wb"); fwrite(yout.data(),4,yout.size(),fo); fclose(fo);
  printf("mode %s: %zu CPU segments, %d frames, threads %s\n",mode.c_str(),mode=="float"?(size_t)1:(size_t)0,nframes,threads?std::to_string(threads).c_str():"default");
  report("frame total",t_frame); if(!t_cpu.empty()){ report("  CPU segments",t_cpu); report("  GNA convs (quantize+request+dequantize)",t_gna); }
  return 0; }
