// nspipe: C++ runtime for the Intel noise-suppression model split into CPU segments (OpenVINO) and GNA convolutions.
//   nspipe hybrid <bundle_dir> <in.f32> <out.f32> [threads] [paced_seconds]
//   nspipe float  <m.xml> <in.f32> <out.f32> [threads] [paced_seconds]       (whole model on the CPU, same frame loop)
// Input: raw float32 16 kHz mono, processed in frames of 2048 samples (128 ms). Prints median per-frame times.
// In paced mode frames are repeated at the real-time rate (one per 128 ms) between the PACED_START / PACED_END markers.
#include "nsengine.h"
static void report(const char* name,std::vector<double> v){ std::sort(v.begin(),v.end()); printf("%s: median %.2f ms, p95 %.2f ms, max %.2f ms\n",name,v[v.size()/2],v[(size_t)(v.size()*0.95)],v.back()); }
static std::vector<float> load_f32(const char* p){ auto b=rdfile(p); std::vector<float> v(b.size()/4); memcpy(v.data(),b.data(),v.size()*4); return v; }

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
    HybridEngine eng; if(!eng.open(path,threads)) return 2;
    for(int f=0;f<nframes;f++){ double t0=now_ms(); eng.process(&xin[(size_t)f*2048],&yout[(size_t)f*2048]); t_frame.push_back(now_ms()-t0); t_cpu.push_back(eng.c_ms); t_gna.push_back(eng.g_ms); }
    if(paced>0){ eng.reset_state(); std::vector<float> tmp(2048); printf("PACED_START\n"); fflush(stdout); double t0=now_ms(); long k=0;
      while(now_ms()-t0<paced*1e3){ eng.process(&xin[(size_t)(k%nframes)*2048],tmp.data()); k++; double w=t0+k*FRAME_MS-now_ms(); if(w>0) std::this_thread::sleep_for(std::chrono::duration<double,std::milli>(w)); } printf("PACED_END %ld\n",k); fflush(stdout); }
  }
  FILE* fo=fopen(argv[4],"wb"); fwrite(yout.data(),4,yout.size(),fo); fclose(fo);
  printf("mode %s: %zu CPU segments, %d frames, threads %s\n",mode.c_str(),mode=="float"?(size_t)1:(size_t)0,nframes,threads?std::to_string(threads).c_str():"default");
  report("frame total",t_frame); if(!t_cpu.empty()){ report("  CPU segments",t_cpu); report("  GNA convs (quantize+request+dequantize)",t_gna); }
  return 0; }
