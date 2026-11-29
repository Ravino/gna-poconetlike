// nsfilter: PipeWire filter node (mono in, mono out) that runs the Intel noise-suppression network on CPU+GNA.
//   nsfilter --bundle DIR [--rate 48000] [--threads N] [--name NAME] [--target NODE] [--latency-ms 320] [--agc-target-db -30] [--max-gain-db 15] [--dry-db -100] [--air-db -100] [--low-shelf-db 0] [--dereverb RT60_seconds] [--dereverb-over 1.0] [--agc]
//   nsfilter --bundle DIR --file in.f32 out.f32 [--rate 48000]      (offline test, no PipeWire; in.f32 is at --rate)
// The model works at 16 kHz in 2048-sample frames, so the graph rate must be an integer multiple of 16000
// (48000 by default). A slow makeup gain (AGC, target RMS -30 dBFS, up to +15 dB, soft limiter) restores the level the model removes;
// frames of digital silence skip the network. Inference runs on a worker thread; the realtime callback only resamples and moves samples
// through lock-free rings. Without --target the node is not linked automatically (route it with wpctl/pw-link).
#include "nsengine.h"
#include <atomic>
#include <csignal>
#include <pipewire/pipewire.h>
#include <pipewire/filter.h>
#include <spa/param/audio/format-utils.h>

// ---------- single-producer single-consumer float ring
struct Ring {
  std::vector<float> b; size_t mask; std::atomic<size_t> head{0}, tail{0};
  explicit Ring(size_t cap){ size_t n=1; while(n<cap) n<<=1; b.assign(n,0.f); mask=n-1; }
  size_t size() const { return head.load(std::memory_order_acquire)-tail.load(std::memory_order_acquire); }
  size_t space() const { return b.size()-size(); }
  size_t push(const float* x,size_t n){ n=std::min(n,space()); size_t h=head.load(std::memory_order_relaxed); for(size_t i=0;i<n;i++) b[(h+i)&mask]=x[i]; head.store(h+n,std::memory_order_release); return n; }
  size_t pop(float* y,size_t n){ n=std::min(n,size()); size_t t=tail.load(std::memory_order_relaxed); for(size_t i=0;i<n;i++) y[i]=b[(t+i)&mask]; tail.store(t+n,std::memory_order_release); return n; }
};

// ---------- windowed-sinc lowpass shared by the decimator and the interpolator
static std::vector<float> design_lowpass(int R){
  const int N=64*R+1, M=N/2; const double fc=7000.0/(16000.0*R); std::vector<double> h(N); double s=0;
  for(int k=0;k<N;k++){ double x=k-M, sinc=x==0?2*fc:sin(2*M_PI*fc*x)/(M_PI*x); double w=0.42-0.5*cos(2*M_PI*k/(N-1))+0.08*cos(4*M_PI*k/(N-1)); h[k]=sinc*w; s+=h[k]; }
  std::vector<float> o(N); for(int k=0;k<N;k++) o[k]=(float)(h[k]/s); return o; }

// ---------- RBJ biquads for the restore stage (48 kHz domain)
struct Biquad { double b0=1,b1=0,b2=0,a1=0,a2=0,z1=0,z2=0;
  void set(double b0_,double b1_,double b2_,double a0,double a1_,double a2_){ b0=b0_/a0; b1=b1_/a0; b2=b2_/a0; a1=a1_/a0; a2=a2_/a0; }
  void highpass(double fs,double f,double Q){ double w=2*M_PI*f/fs,c=cos(w),a=sin(w)/(2*Q); set((1+c)/2,-(1+c),(1+c)/2,1+a,-2*c,1-a); }
  void lowshelf(double fs,double f,double gdb,double S=1.0){ double A=pow(10,gdb/40),w=2*M_PI*f/fs,c=cos(w),sn=sin(w),al=sn/2*sqrt((A+1/A)*(1/S-1)+2),sq=2*sqrt(A)*al;
    set(A*((A+1)-(A-1)*c+sq),2*A*((A-1)-(A+1)*c),A*((A+1)-(A-1)*c-sq),(A+1)+(A-1)*c+sq,-2*((A-1)+(A+1)*c),(A+1)+(A-1)*c-sq); }
  float run(float x){ double y=b0*x+z1; z1=b1*x-a1*y+z2; z2=b2*x-a2*y; return (float)y; } };

// ---------- late-reverberation suppression (spectral subtraction with an exponential decay model), runs at 16 kHz on the model output
struct Dereverb {
  static const int NF=512, HOP=128, NB=NF/2+1; int nd; float decay, over, gmin; bool on=false;
  std::vector<float> win, inbuf, olab; std::vector<std::vector<float>> hist; int hpos=0; std::vector<float> gprev;
  std::vector<double> cs, sn; std::vector<int> rev;
  void init(double rt60,double over_,double gmin_db,double early_ms){
    on=true; over=(float)over_; gmin=(float)pow(10.0,gmin_db/20); nd=std::max(1,(int)lround(early_ms*1e-3*16000/HOP)); double delta=3*log(10.0)/rt60; decay=(float)exp(-2*delta*nd*HOP/16000.0);
    win.resize(NF); for(int i=0;i<NF;i++) win[i]=(float)sqrt(0.5-0.5*cos(2*M_PI*(i+0.5)/NF)); inbuf.assign(NF,0.f); olab.assign(NF,0.f); gprev.assign(NB,1.f);
    hist.assign(nd+1,std::vector<float>(NB,0.f)); cs.resize(NF/2); sn.resize(NF/2); for(int i=0;i<NF/2;i++){ cs[i]=cos(2*M_PI*i/NF); sn[i]=sin(2*M_PI*i/NF); }
    rev.resize(NF); int bits=9; for(int i=0;i<NF;i++){ int r=0; for(int b=0;b<bits;b++) if(i>>b&1) r|=1<<(bits-1-b); rev[i]=r; } }
  void fft(std::vector<double>& re,std::vector<double>& im,bool inv){
    for(int i=0;i<NF;i++){ int j=rev[i]; if(j>i){ std::swap(re[i],re[j]); std::swap(im[i],im[j]); } }
    for(int len=2;len<=NF;len<<=1){ int step=NF/len; for(int i=0;i<NF;i+=len) for(int k=0;k<len/2;k++){ double c=cs[k*step], s=inv?sn[k*step]:-sn[k*step];
      int a=i+k,b=i+k+len/2; double tr=re[b]*c-im[b]*s, ti=re[b]*s+im[b]*c; re[b]=re[a]-tr; im[b]=im[a]-ti; re[a]+=tr; im[a]+=ti; } } }
  // in/out: n samples (multiple of HOP); output is delayed by NF-HOP samples
  void run(const float* in,float* out,int n){
    std::vector<double> re(NF),im(NF);
    for(int p=0;p<n;p+=HOP){
      memmove(inbuf.data(),inbuf.data()+HOP,(NF-HOP)*4); memcpy(inbuf.data()+NF-HOP,in+p,HOP*4);
      for(int i=0;i<NF;i++){ re[i]=inbuf[i]*win[i]; im[i]=0; } fft(re,im,false);
      auto& cur=hist[hpos]; auto& old=hist[(hpos+1)%(nd+1)]; // old = power nd hops ago (ring of nd+1)
      for(int k=0;k<NB;k++) cur[k]=(float)(re[k]*re[k]+im[k]*im[k]);
      for(int k=0;k<NB;k++){ float lam=decay*old[k], P=cur[k]+1e-12f; float g=1.f-over*lam/P; g=std::min(1.f,std::max(gmin,g)); g=std::max(g,gprev[k]*0.85f); gprev[k]=g; re[k]*=g; im[k]*=g; if(k>0&&k<NF/2){ re[NF-k]=re[k]; im[NF-k]=-im[k]; } }
      hpos=(hpos+1)%(nd+1); fft(re,im,true);
      for(int i=0;i<NF;i++) olab[i]+=(float)(re[i]/NF)*win[i]*0.5f;
      memcpy(out+p,olab.data(),HOP*4); memmove(olab.data(),olab.data()+HOP,(NF-HOP)*4); memset(olab.data()+NF-HOP,0,HOP*4); } }
};

struct Decimator {
  int R; std::vector<float> h, hist, buf; int phase=0;
  explicit Decimator(int r):R(r),h(design_lowpass(r)),hist(h.size()-1,0.f),buf(h.size()+16384){}
  // returns number of output samples written (n/R, +-1 depending on phase)
  size_t run(const float* in,size_t n,float* out){
    const size_t T=h.size(); if(buf.size()<hist.size()+n) buf.resize(hist.size()+n); memcpy(buf.data(),hist.data(),hist.size()*4); memcpy(buf.data()+hist.size(),in,n*4); size_t no=0;
    for(size_t i=0;i<n;i++){ if(phase==0){ float y=0; const float* p=buf.data()+i+T-1; for(size_t k=0;k<T;k++) y+=h[k]*p[-(ptrdiff_t)k]; out[no++]=y; phase=R; } phase--; }
    memcpy(hist.data(),buf.data()+n,hist.size()*4); return no; }
};
struct Interpolator {
  int R; std::vector<float> h, hist; // hist: previous input samples, newest last
  explicit Interpolator(int r):R(r),h(design_lowpass(r)),hist((h.size()+r-1)/r,0.f){}
  void run(const float* in,size_t n,float* out){ // writes n*R samples
    const size_t L=hist.size(); std::vector<float> buf(L+n); memcpy(buf.data(),hist.data(),L*4); memcpy(buf.data()+L,in,n*4);
    for(size_t i=0;i<n;i++) for(int r=0;r<R;r++){ float y=0; for(size_t j=0;j<L;j++){ size_t k=j*R+r; if(k<h.size()) y+=h[k]*buf[i+L-j]; } out[i*R+r]=y*R; }
    memcpy(hist.data(),buf.data()+n,L*4); }
};

// ---------- denoising pipeline: graph-rate samples in -> graph-rate samples out
struct Pipeline {
  int R; HybridEngine eng; Decimator dec; Interpolator itp; Ring rin, rout; std::atomic<bool> run{true}; std::thread th;
  std::atomic<long> underruns{0}, overruns{0}, frames{0}; std::atomic<double> last_ms{0}; std::vector<float> scratch;
  double agc_target_db=-30, agc_max_db=15; bool agc=false; double gain=1.0; std::atomic<long> skipped{0}; double dry_db=-100; float dry_tail[640]={0}; Dereverb drv;
  // restore stage: the model works at 16 kHz and thins the lows, so the band above 8 kHz comes back from the aligned input (gated by the denoised signal) and the lows get a shelf
  double air_db=-100, low_db=0, low_hz=250; Biquad hp1,hp2,lows; std::vector<float> adl; size_t apos=0, adelay=0; double aenv=0;
  void setup_restore(size_t prefill,int rate){ if(air_db>-90){ adelay=prefill+(size_t)640*R+(size_t)2*(32*R)*1+(drv.on?(size_t)(Dereverb::NF-Dereverb::HOP)*R:0); adl.assign(adelay+1,0.f); hp1.highpass(rate,8000,0.541); hp2.highpass(rate,8000,1.307); } if(low_db!=0) lows.lowshelf(rate,low_hz,low_db); }
  Pipeline(int r,size_t out_cap):R(r),dec(r),itp(r),rin(1<<17),rout(out_cap),scratch(16384){}
  // realtime side: n samples in, n samples out (silence while the pipeline has nothing yet)
  void block(const float* in,float* out,size_t n){
    std::vector<float>& tmp=scratch; if(tmp.size()<n) tmp.resize(n); size_t m=dec.run(in,n,tmp.data()); if(rin.push(tmp.data(),m)<m) overruns++;
    size_t got=rout.pop(out,n); if(got<n){ memset(out+got,0,(n-got)*4); underruns++; }
    if(low_db!=0) for(size_t i=0;i<n;i++) out[i]=lows.run(out[i]);
    if(air_db>-90){ const float g=(float)pow(10.0,air_db/20); const double aa=1-exp(-1.0/(0.005*16000*R)), ar=1-exp(-1.0/(0.08*16000*R));
      for(size_t i=0;i<n;i++){ float h=hp2.run(hp1.run(in[i])); adl[apos]=h; size_t rp=(apos+1)%adl.size(); float d=adl[rp]; apos=rp; // d = h delayed by adelay samples
        double a=fabs(out[i]); aenv+=(a-aenv)*(a>aenv?aa:ar); float gate=(float)std::min(1.0,aenv/0.004); out[i]+=g*gate*d; } } }
  // slow makeup gain towards a target RMS on frames that contain speech-level signal; soft limiter at the end
  void apply_agc(float* y){
    double e=0; for(int i=0;i<FRAME_SAMPLES;i++) e+=(double)y[i]*y[i]; double rms_db=10*log10(e/FRAME_SAMPLES+1e-12);
    if(rms_db>-60){ double want=std::min(std::max(agc_target_db-rms_db,0.0),agc_max_db); double g=pow(10.0,want/20); gain+=(g-gain)*(g<gain?0.5:0.15); } // fast down, slow up
    else gain+=(1.0-gain)*0.05;
    for(int i=0;i<FRAME_SAMPLES;i++){ double v=y[i]*gain; y[i]=(float)(fabs(v)<0.8?v:copysign(0.8+0.2*tanh((fabs(v)-0.8)/0.2),v)); } }
  // worker side: process one frame if enough input is queued
  bool step(){
    if(rin.size()<(size_t)FRAME_SAMPLES) return false; float x[FRAME_SAMPLES], y[FRAME_SAMPLES]; rin.pop(x,FRAME_SAMPLES);
    float mx=0; for(int i=0;i<FRAME_SAMPLES;i++) mx=std::max(mx,fabsf(x[i]));
    if(mx<1e-6f){ memset(y,0,sizeof y); skipped++; last_ms=0; } // digital silence: nothing to denoise, skip the network
    else { double t0=now_ms(); eng.process(x,y); last_ms=now_ms()-t0; frames++;
      // parallel dry path: the model removes quiet speech together with the noise, so add the original back, aligned by the model delay (640 samples)
      if(dry_db>-90){ const float k=(float)pow(10.0,dry_db/20); for(int i=0;i<FRAME_SAMPLES;i++) y[i]+=k*(i<640?dry_tail[i]:x[i-640]); }
      if(agc) apply_agc(y); }
    memcpy(dry_tail,x+FRAME_SAMPLES-640,sizeof dry_tail);
    if(drv.on){ float t[FRAME_SAMPLES]; drv.run(y,t,FRAME_SAMPLES); memcpy(y,t,sizeof t); }
    std::vector<float> up((size_t)FRAME_SAMPLES*R); itp.run(y,FRAME_SAMPLES,up.data()); if(rout.push(up.data(),up.size())<up.size()) overruns++; return true; }
  void start(){ th=std::thread([this]{ while(run){ if(!step()) std::this_thread::sleep_for(std::chrono::milliseconds(2)); } }); }
  void stop(){ run=false; if(th.joinable()) th.join(); }
};

// ---------- PipeWire glue
struct Port {};
struct App { pw_main_loop* loop; pw_filter* filter; Port *pin,*pout; Pipeline* pl; int rate; std::atomic<long> bad_rate{0}; };
static void on_process(void* d, spa_io_position* pos){
  App* a=(App*)d; uint32_t n=pos->clock.duration; float* in=(float*)pw_filter_get_dsp_buffer(a->pin,n); float* out=(float*)pw_filter_get_dsp_buffer(a->pout,n);
  if(!out) return; if((int)pos->clock.rate.denom!=a->rate){ memset(out,0,n*4); a->bad_rate++; return; }
  static const std::vector<float> zeros(16384,0.f); if(n>zeros.size()){ memset(out,0,n*4); return; }
  a->pl->block(in?in:zeros.data(),out,n); } // unconnected input counts as silence
static const pw_filter_events fev=[]{ pw_filter_events e{}; e.version=PW_VERSION_FILTER_EVENTS; e.process=on_process; return e; }();
static void on_signal(void* d,int){ pw_main_loop_quit(((App*)d)->loop); }

int main(int argc,char** argv){
  std::string bundle,name="gna-denoise",target,fin,fout; int rate=48000,threads=0; double latency=320; bool file=false, agc_on=false; double agc_t=-30, agc_m=15, dry=-100, air=-100, lows_db=0, drv_rt=0, drv_over=1.0;
  for(int i=1;i<argc;i++){ std::string a=argv[i]; auto nx=[&]{ if(i+1>=argc){ fprintf(stderr,"missing value for %s\n",a.c_str()); exit(1);} return std::string(argv[++i]); };
    if(a=="--bundle") bundle=nx(); else if(a=="--rate") rate=atoi(nx().c_str()); else if(a=="--threads") threads=atoi(nx().c_str()); else if(a=="--name") name=nx();
    else if(a=="--target") target=nx(); else if(a=="--latency-ms") latency=atof(nx().c_str()); else if(a=="--agc-target-db") agc_t=atof(nx().c_str()); else if(a=="--max-gain-db") agc_m=atof(nx().c_str()); else if(a=="--dry-db") dry=atof(nx().c_str()); else if(a=="--air-db") air=atof(nx().c_str()); else if(a=="--low-shelf-db") lows_db=atof(nx().c_str()); else if(a=="--dereverb") drv_rt=atof(nx().c_str()); else if(a=="--dereverb-over") drv_over=atof(nx().c_str()); else if(a=="--agc") agc_on=true; else if(a=="--file"){ file=true; fin=nx(); fout=nx(); }
    else { fprintf(stderr,"unknown option %s\n",a.c_str()); return 1; } }
  if(bundle.empty()||rate<16000||rate%16000){ fprintf(stderr,"usage: nsfilter --bundle DIR [--rate N*16000] [--threads N] [--name NAME] [--target NODE] [--latency-ms MS] | --file in.f32 out.f32\n"); return 1; }
  int R=rate/16000; size_t prefill=(size_t)(latency*1e-3*rate);
  if(file){ // offline: synchronous, big output ring, no prefill
    auto b=rdfile(fin); size_t n=b.size()/4; const float* x=(const float*)b.data(); Pipeline pl(R,(n/R+4*FRAME_SAMPLES)*R+(1<<16)); pl.dry_db=dry; pl.air_db=air; pl.low_db=lows_db; if(drv_rt>0) pl.drv.init(drv_rt,drv_over,-15,40); pl.setup_restore(0,rate); pl.agc=agc_on; pl.agc_target_db=agc_t; pl.agc_max_db=agc_m; if(!pl.eng.open(bundle,threads)) return 2;
    std::vector<float> y(n); const size_t CH=1024; std::vector<float> o(CH); size_t produced=0; std::vector<float> all; std::vector<double> ft;
    for(size_t i=0;i+CH<=n;i+=CH){ pl.block(x+i,o.data(),CH); all.insert(all.end(),o.begin(),o.end()); while(pl.step()) ft.push_back(pl.last_ms); }
    // flush the output produced by the last frames (the zeros returned meanwhile are removed by the delay alignment below)
    std::vector<float> rest(pl.rout.size()); pl.rout.pop(rest.data(),rest.size()); all.insert(all.end(),rest.begin(),rest.end()); (void)produced;
    FILE* f=fopen(fout.c_str(),"wb"); fwrite(all.data(),4,all.size(),f); fclose(f); std::sort(ft.begin(),ft.end());
    printf("offline: %zu in, %zu out samples, %zu frames, median frame %.1f ms, underruns(expected during warmup) %ld\n",n,all.size(),ft.size(),ft.empty()?0.0:ft[ft.size()/2],pl.underruns.load()); return 0; }

  pw_init(&argc,&argv); Pipeline pl(R,(size_t)rate*2); pl.dry_db=dry; pl.air_db=air; pl.low_db=lows_db; if(drv_rt>0) pl.drv.init(drv_rt,drv_over,-15,40); pl.setup_restore(prefill,rate); pl.agc=agc_on; pl.agc_target_db=agc_t; pl.agc_max_db=agc_m; if(!pl.eng.open(bundle,threads)) return 2;
  { std::vector<float> z(FRAME_SAMPLES,0.f),y(FRAME_SAMPLES); pl.eng.process(z.data(),y.data()); pl.eng.reset_state(); } // warm-up
  { std::vector<float> zeros(prefill,0.f); pl.rout.push(zeros.data(),zeros.size()); }
  App app{}; app.pl=&pl; app.rate=rate; app.loop=pw_main_loop_new(nullptr);
  pw_loop_add_signal(pw_main_loop_get_loop(app.loop),SIGINT,on_signal,&app); pw_loop_add_signal(pw_main_loop_get_loop(app.loop),SIGTERM,on_signal,&app);
  char lat[64]; snprintf(lat,sizeof lat,"1024/%d",rate);
  pw_properties* p=pw_properties_new(PW_KEY_NODE_NAME,name.c_str(),PW_KEY_NODE_DESCRIPTION,"GNA noise suppression",PW_KEY_MEDIA_TYPE,"Audio",PW_KEY_MEDIA_CATEGORY,"Filter",PW_KEY_MEDIA_ROLE,"DSP",PW_KEY_NODE_LATENCY,lat,nullptr);
  if(target.empty()) pw_properties_set(p,PW_KEY_NODE_AUTOCONNECT,"false"); else pw_properties_set(p,PW_KEY_TARGET_OBJECT,target.c_str());
  app.filter=pw_filter_new_simple(pw_main_loop_get_loop(app.loop),name.c_str(),p,&fev,&app);
  app.pin=(Port*)pw_filter_add_port(app.filter,PW_DIRECTION_INPUT,PW_FILTER_PORT_FLAG_MAP_BUFFERS,sizeof(Port),pw_properties_new(PW_KEY_FORMAT_DSP,"32 bit float mono audio",PW_KEY_PORT_NAME,"input",nullptr),nullptr,0);
  app.pout=(Port*)pw_filter_add_port(app.filter,PW_DIRECTION_OUTPUT,PW_FILTER_PORT_FLAG_MAP_BUFFERS,sizeof(Port),pw_properties_new(PW_KEY_FORMAT_DSP,"32 bit float mono audio",PW_KEY_PORT_NAME,"output",nullptr),nullptr,0);
  if(pw_filter_connect(app.filter,PW_FILTER_FLAG_RT_PROCESS,nullptr,0)<0){ fprintf(stderr,"cannot connect the filter\n"); return 3; }
  pl.start(); printf("nsfilter '%s' running at %d Hz, latency cushion %.0f ms\n",name.c_str(),rate,latency); fflush(stdout);
  std::thread rep([&]{ long lu=0; while(pl.run){ for(int i=0;i<100&&pl.run;i++) std::this_thread::sleep_for(std::chrono::milliseconds(100)); long u=pl.underruns, bad=app.bad_rate; if(u!=lu||bad){ fprintf(stderr,"nsfilter: underruns %ld overruns %ld wrong-rate blocks %ld last frame %.1f ms\n",u,pl.overruns.load(),bad,pl.last_ms.load()); lu=u; } } });
  pw_main_loop_run(app.loop); pl.stop(); rep.join(); pw_filter_destroy(app.filter); pw_main_loop_destroy(app.loop); pw_deinit(); return 0; }
