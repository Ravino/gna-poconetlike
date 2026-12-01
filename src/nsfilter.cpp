// nsfilter: PipeWire virtual microphone that runs the Intel noise-suppression network on CPU+GNA.
//   nsfilter --bundle DIR --capture NODE --source NAME [--description TEXT] [--rate 48000] [--threads N] [--latency-ms 320]
//            [--air-db G] [--low-shelf-db G] [--rt PRIO] [--pre-agc TARGET_DB] [--declick DB] [--dereverb RT60 [--dereverb-over X]] [--agc ...] [--dry-db G]
//   nsfilter --bundle DIR --file in.f32 out.f32 [options]      (offline test, no PipeWire; in.f32 is at --rate)
// A capture stream records the microphone NODE (WirePlumber keeps it linked, also after unplug) and a playback stream
// publishes the result as a normal Audio/Source called NAME; both share a node.group so they run in one cycle.
// The model works at 16 kHz in 2048-sample frames, so the rate must be a multiple of 16000. Inference runs on a worker
// thread; the realtime callbacks only resample and move samples through lock-free rings. When nobody reads the virtual
// microphone for 1.5 s the worker stops computing and the GNA stays free.
#include <climits>
#include "nsengine.h"
#include <atomic>
#include <dbus/dbus.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <csignal>
#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>
#include <pipewire/stream.h>

// ---------- single-producer single-consumer float ring
struct Ring {
  std::vector<float> b; size_t mask; std::atomic<size_t> head{0}, tail{0};
  explicit Ring(size_t cap){ size_t n=1; while(n<cap) n<<=1; b.assign(n,0.f); mask=n-1; }
  size_t size() const { return head.load(std::memory_order_acquire)-tail.load(std::memory_order_acquire); }
  size_t space() const { return b.size()-size(); }
  size_t push(const float* x,size_t n){ n=std::min(n,space()); size_t h=head.load(std::memory_order_relaxed); for(size_t i=0;i<n;i++) b[(h+i)&mask]=x[i]; head.store(h+n,std::memory_order_release); return n; }
  size_t pop(float* y,size_t n){ if(size()>b.size()) tail.store(head.load()); n=std::min(n,size()); size_t t=tail.load(std::memory_order_relaxed); for(size_t i=0;i<n;i++) y[i]=b[(t+i)&mask]; tail.store(t+n,std::memory_order_release); return n; }
};

// ---------- windowed-sinc lowpass shared by the decimator and the interpolator
static std::vector<float> design_lowpass(int R,double fc_hz=7000.0){
  const int N=64*R+1, M=N/2; const double fc=fc_hz/(16000.0*R); std::vector<double> h(N); double s=0;
  for(int k=0;k<N;k++){ double x=k-M, sinc=x==0?2*fc:sin(2*M_PI*fc*x)/(M_PI*x); double w=0.42-0.5*cos(2*M_PI*k/(N-1))+0.08*cos(4*M_PI*k/(N-1)); h[k]=sinc*w; s+=h[k]; }
  std::vector<float> o(N); for(int k=0;k<N;k++) o[k]=(float)(h[k]/s); return o; }

// ---------- RBJ biquads for the restore stage (48 kHz domain)
struct Biquad { double b0=1,b1=0,b2=0,a1=0,a2=0,z1=0,z2=0;
  void set(double b0_,double b1_,double b2_,double a0,double a1_,double a2_){ b0=b0_/a0; b1=b1_/a0; b2=b2_/a0; a1=a1_/a0; a2=a2_/a0; }
  void lowpass(double fs,double f,double Q){ double w=2*M_PI*f/fs,c=cos(w),a=sin(w)/(2*Q); set((1-c)/2,1-c,(1-c)/2,1+a,-2*c,1-a); }
  void highpass(double fs,double f,double Q){ double w=2*M_PI*f/fs,c=cos(w),a=sin(w)/(2*Q); set((1+c)/2,-(1+c),(1+c)/2,1+a,-2*c,1-a); }
  void lowshelf(double fs,double f,double gdb,double S=1.0){ double A=pow(10,gdb/40),w=2*M_PI*f/fs,c=cos(w),sn=sin(w),al=sn/2*sqrt((A+1/A)*(1/S-1)+2),sq=2*sqrt(A)*al;
    set(A*((A+1)-(A-1)*c+sq),2*A*((A-1)-(A+1)*c),A*((A+1)-(A-1)*c-sq),(A+1)+(A-1)*c+sq,-2*((A-1)+(A+1)*c),(A+1)+(A-1)*c-sq); }
  void highshelf(double fs,double f,double gdb,double S=1.0){ double A=pow(10,gdb/40),w=2*M_PI*f/fs,c=cos(w),sn=sin(w),al=sn/2*sqrt((A+1/A)*(1/S-1)+2),sq=2*sqrt(A)*al;
    set(A*((A+1)+(A-1)*c+sq),-2*A*((A-1)+(A+1)*c),A*((A+1)+(A-1)*c-sq),(A+1)-(A-1)*c+sq,2*((A-1)-(A+1)*c),(A+1)-(A-1)*c-sq); }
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
  explicit Interpolator(int r,double fc_hz=7000.0):R(r),h(design_lowpass(r,fc_hz)),hist((h.size()+r-1)/r,0.f){}
  void run(const float* in,size_t n,float* out){ // writes n*R samples
    const size_t L=hist.size(); std::vector<float> buf(L+n); memcpy(buf.data(),hist.data(),L*4); memcpy(buf.data()+L,in,n*4);
    for(size_t i=0;i<n;i++) for(int r=0;r<R;r++){ float y=0; for(size_t j=0;j<L;j++){ size_t k=j*R+r; if(k<h.size()) y+=h[k]*buf[i+L-j]; } out[i*R+r]=y*R; }
    memcpy(hist.data(),buf.data()+n,L*4); }
};

// ---------- keyboard-click suppressor: a short burst that is far above both its neighbours (20..80 ms away on each side) is pulled down to the neighbour level
// (speech sounds always have loud neighbours, so consonants are not touched; clicks over continuous speech stay)
struct Declick {
  double thr_db=0; bool on=false; long hits=0;
  void run(float* y,int n){
    const int B=64, nb=n/B, W0=8, W1=20; std::vector<float> e(nb), g(nb,1.f);
    for(int j=0;j<nb;j++){ double a=0; for(int i=0;i<B;i++) a+=(double)y[j*B+i]*y[j*B+i]; e[j]=(float)(a/B); }
    const float thr=(float)pow(10.0,thr_db/10);
    for(int j=0;j<nb;j++){
      auto avg=[&](int a,int b,bool& ok){ double s=0; int c=0; for(int k=a;k<=b;k++) if(k>=0&&k<nb){ s+=e[k]; c++; } ok=c>=4; return c?s/c:0.0; };
      bool okl,okr; double l=avg(j-W1,j-W0,okl), r=avg(j+W0,j+W1,okr);
      if(!okl&&!okr) continue; double bg=okl&&okr?std::max(l,r):(okl?l:r); bg=std::max(bg,1e-9);
      if(e[j]>1e-7f && e[j]>bg*thr){ g[j]=(float)std::max(0.06,sqrt(bg/e[j])); hits++; } }
    // widen by one bin each side, smooth the gain curve sample by sample
    std::vector<float> g2(g); for(int j=0;j<nb;j++) if(g[j]<1.f){ if(j>0) g2[j-1]=std::min(g2[j-1],g[j]); if(j+1<nb) g2[j+1]=std::min(g2[j+1],g[j]); }
    float cur=1.f; for(int j=0;j<nb;j++) for(int i=0;i<B;i++){ float t=g2[j]; cur+=(t-cur)*(t<cur?0.25f:0.08f); y[j*B+i]*=cur; } }
};

// ---------- scheduling priority through RTKit (the system service PipeWire uses too; no limits.d changes needed)
static bool rtkit_call(const char* method,long tid,int level){
  DBusError err; dbus_error_init(&err); DBusConnection* c=dbus_bus_get_private(DBUS_BUS_SYSTEM,&err); if(!c){ dbus_error_free(&err); return false; }
  dbus_connection_set_exit_on_disconnect(c,FALSE);
  DBusMessage* m=dbus_message_new_method_call("org.freedesktop.RealtimeKit1","/org/freedesktop/RealtimeKit1","org.freedesktop.RealtimeKit1",method); bool ok=false;
  if(m){ dbus_uint64_t pid=getpid(), t=tid; dbus_uint32_t u=level; dbus_int32_t n=level;
    if(!strcmp(method,"MakeThreadHighPriorityWithPID")) dbus_message_append_args(m,DBUS_TYPE_UINT64,&pid,DBUS_TYPE_UINT64,&t,DBUS_TYPE_INT32,&n,DBUS_TYPE_INVALID);
    else dbus_message_append_args(m,DBUS_TYPE_UINT64,&pid,DBUS_TYPE_UINT64,&t,DBUS_TYPE_UINT32,&u,DBUS_TYPE_INVALID);
    DBusMessage* r=dbus_connection_send_with_reply_and_block(c,m,2000,&err); if(r){ ok=true; dbus_message_unref(r); } else { fprintf(stderr,"nsfilter: rtkit %s failed: %s\n",method,err.message?err.message:"?"); dbus_error_free(&err); } dbus_message_unref(m); }
  dbus_connection_close(c); dbus_connection_unref(c); return ok; }
static bool g_rt=false; static int g_rt_prio=10;
// rtkit-daemon is D-Bus activated: at boot the first requests race its start-up and are refused ("Operation not permitted"), so retry for a few seconds
static bool rtkit_retry(const char* method,long tid,int level){ for(int i=0;i<20;i++){ if(rtkit_call(method,tid,level)) return true; std::this_thread::sleep_for(std::chrono::milliseconds(500)); } return false; }
static void rt_thread_nice(){ if(!g_rt) return; rtkit_retry("MakeThreadHighPriorityWithPID",syscall(SYS_gettid),-15); }
static void rt_thread_fifo(){ if(!g_rt) return; struct rlimit rl={190000,190000}; setrlimit(RLIMIT_RTTIME,&rl); rtkit_retry("MakeThreadRealtimeWithPID",syscall(SYS_gettid),g_rt_prio); }

// ---------- neural voice-activity gate: Silero VAD (OpenVINO, CPU, ~0.2 ms per 32 ms window) decides on the raw input whether somebody speaks.
// The denoised output is attenuated by depth_db while there is no speech. The decision is made on the input timeline and applied to the output
// delayed by the model (+dereverb) latency, so the gate opens before a word starts (look-ahead) and stays open for hang_ms after it.
struct VadGate {
  bool on=false; ov::InferRequest rq; ov::Tensor tin, tst, tsr; float ctx[64]={0}; double thr=0.15, depth=0.0316, aa=0, ar=0; int hang_w=8, la_w=2;
  std::vector<float> P; std::vector<char> S; long base=0; float gcur=1.f; double thr_hi=-1, min_db=-200;   // thr_hi: a speech run (P>=thr) only counts if it reaches thr_hi; min_db: windows quieter than this never count
  bool open(ov::Core& core,const std::string& path,double thr_,double hang_ms,double depth_db,double att_ms,double rel_ms){
    thr=thr_; hang_w=(int)lround(hang_ms/32.0); depth=pow(10.0,depth_db/20); aa=1-exp(-1.0/(att_ms*16)); ar=1-exp(-1.0/(rel_ms*16));
    try { auto cm=core.compile_model(core.read_model(path),"CPU"); rq=cm.create_infer_request();
      tin=ov::Tensor(ov::element::f32,ov::Shape{1,576}); tst=ov::Tensor(ov::element::f32,ov::Shape{2,1,128}); tsr=ov::Tensor(ov::element::i64,ov::Shape{});
      *tsr.data<int64_t>()=16000; rq.set_tensor("input",tin); rq.set_tensor("state",tst); rq.set_tensor("sr",tsr);
    } catch(const std::exception& e){ fprintf(stderr,"nsfilter: vad model %s: %s\n",path.c_str(),e.what()); return false; }
    reset(); on=true; fprintf(stderr,"nsfilter: vad gate on (thr %.2f, hang %d windows, depth %.0f dB)\n",thr,hang_w,depth_db); return true; }
  void reset(){ memset(tst.data<float>(),0,tst.get_byte_size()); memset(ctx,0,sizeof ctx); P.clear(); S.clear(); base=0; gcur=1.f; }
  // x: one frame of FRAME_SAMPLES samples at 16 kHz = 4 windows of 512
  void run(const float* x){
    for(int w=0;w<FRAME_SAMPLES/512;w++){ float* in=tin.data<float>(); memcpy(in,ctx,64*4); memcpy(in+64,x+w*512,512*4); memcpy(ctx,x+w*512+448,64*4);
      rq.infer(); { float pv=rq.get_tensor("output").data<float>()[0]; double e=0; for(int i=0;i<512;i++) e+=(double)x[w*512+i]*x[w*512+i]; if(10*log10(e/512+1e-12)<min_db) pv=0.f; P.push_back(pv); } memcpy(tst.data<float>(),rq.get_tensor("stateN").data<float>(),tst.get_byte_size()); }
    if(P.size()>256){ P.erase(P.begin(),P.begin()+128); base+=128; } recompute(); }
  void recompute(){ S.assign(P.size(),0); const float hi=(float)(thr_hi>0?thr_hi:thr); size_t i=0; while(i<P.size()){ if(P[i]>=thr){ size_t j=i; float mx=0; while(j<P.size()&&P[j]>=thr){ mx=std::max(mx,P[j]); j++; } if(mx>=hi) for(size_t k=i;k<j;k++) S[k]=1; i=j; } else i++; } }
  bool is_open(long w0) const { long last=base+(long)P.size()-1; long a=w0-hang_w, b=std::min(last,w0+la_w); if(a<base) a=base; for(long k=a;k<=b;k++) if(S[k-base]) return true; return false; }
  // y: the frame produced from the latest input frame; its sample i belongs to the input sample (frame start + i - D)
  void apply(float* y,int D){
    const long T=base+(long)P.size(); long prev=LONG_MIN; bool op=true;
    for(int i=0;i<FRAME_SAMPLES;i++){ long off=i-D; long w0=(T-FRAME_SAMPLES/512)+(off>=0?off/512:-((-off+511)/512)); if(w0!=prev){ op=is_open(w0); prev=w0; }
      const float t=op?1.f:(float)depth; gcur+=(t-gcur)*(float)(t>gcur?aa:ar); y[i]*=gcur; } }
};

// ---------- high-band student (8..16 kHz regenerated from the denoised 16 kHz voice): causal-ish conv net, every convolution runs on the GNA.
// The net maps the voice (low-passed at 7 kHz) to the 8..16 kHz band as an inverted base band at 16 kHz (see py train_bwe_v2). It is applied to a window of
// 160 history + 2048 new + 160 look-ahead samples, so its output lags the input by 160 samples (10 ms); the main path is delayed to match.
struct BwePath {
  static const int CTX=160, NW=2048+2*160;
  struct Lay { GnaL g; int C=0,F=0,K=0,S=1,P=0; std::vector<float> bias; std::string name; };
  std::vector<Lay> L; bool on=false; double gain=2.0, clip=0.08; std::vector<float> hist, win; Interpolator itp{3,7800.0}; Biquad hp1,hp2,lp1,lp2; std::vector<float> dl; size_t dpos=0; int delay48=0;
  std::vector<float> e0,e1,e2,e3,e4,e5,e6,pc,sc,mm,ob; double ms=0; long ph=0;
  Lay* get(const char* n){ for(auto& l:L) if(l.name==n) return &l; return nullptr; }
  static int ow(int w,int k,int s,int p){ return (w+2*p-k)/s+1; }
  bool open(const std::string& dir,double gain_,int delay_){
    gain=gain_; auto blob=rdfile(dir+"/bwe.bin"); std::ifstream f(dir+"/bwe.txt"); if(!f){ fprintf(stderr,"nsfilter: no %s/bwe.txt\n",dir.c_str()); return false; }
    std::string name; int C,Cp,F,K,S,P; size_t off; int wo0=0;
    std::map<std::string,int> inw; int w_e0=NW; // input widths follow the net topology
    while(f>>name>>C>>Cp>>F>>K>>S>>P>>off){
      int W=NW; if(name=="e1") W=ow(NW,9,1,4); else if(name=="e2") W=ow(ow(NW,9,1,4),9,2,4); else if(name=="e3") W=ow(ow(ow(NW,9,1,4),9,2,4),9,2,4);
      else if(name=="e4"||name=="e5"||name=="e6"||name=="pc") W=NW/8; else if(name=="e0"||name=="sc"||name=="out") W=NW;
      Lay l; l.name=name; l.C=C; l.F=F; l.K=K; l.S=S; l.P=P; GnaL& g=l.g; g.k=0; g.H=1; g.W=W; g.Cp=Cp; g.C=C; g.F=F; g.KH=1; g.KW=K; g.SH=1; g.SW=S; g.PH=0; g.PW=P;
      const char* b=blob.data()+off; size_t nw=(size_t)F*K*Cp; const float* sxc=(const float*)(b+nw*2); const float* swf=sxc+Cp; const float* bias=swf+F;
      g.sxc.assign(sxc,sxc+Cp); g.swf.assign(swf,swf+F); g.build((const int16_t*)b); l.bias.assign(bias,bias+F); L.push_back(std::move(l)); (void)wo0; (void)w_e0; }
    if(L.size()!=10){ fprintf(stderr,"nsfilter: bwe bundle has %zu layers, expected 10\n",L.size()); return false; }
    hist.assign(2*160,0.f); win.assign(NW,0.f); e0.resize(24*NW); e1.resize(32*(NW/2)); e2.resize(48*(NW/4)); e3.resize(48*(NW/8)); e4=e5=e6=e3; pc.resize(24*(NW/8)); sc.resize(24*NW); mm.resize(24*NW); ob.resize(NW);
    hp1.highpass(48000,8000,0.541); hp2.highpass(48000,8000,1.307); lp1.lowpass(48000,15500,0.541); lp2.lowpass(48000,15500,1.307);
    delay48=delay_; dl.assign((size_t)std::max(delay48,1),0.f); on=true; fprintf(stderr,"nsfilter: bwe on (gain %.2f, main path delayed %d samples)\n",gain,delay48); return true; }
  static void act(float* y,int F,int W,const std::vector<float>& b,bool lrelu){ for(int f=0;f<F;f++){ float* r=y+(size_t)f*W; const float bb=b[f]; for(int i=0;i<W;i++){ float v=r[i]+bb; r[i]=(lrelu&&v<0)?0.2f*v:v; } } }
  void layer(const char* n,const float* in,float* out,bool lrelu){ Lay* l=get(n); l->g.run(in,out); int OW=ow(l->g.W,l->K,l->S,l->P); act(out,l->F,OW,l->bias,lrelu); }
  // y16: one frame of 2048 samples; hb48: 6144 samples of the regenerated 8..16 kHz band, aligned to the main path before its delay
  void process(const float* y16,float* hb48){
    double t0=now_ms(); memcpy(win.data(),hist.data(),320*4); memcpy(win.data()+320,y16,2048*4); memcpy(hist.data(),win.data()+2048,320*4);
    layer("e0",win.data(),e0.data(),true); layer("e1",e0.data(),e1.data(),true); layer("e2",e1.data(),e2.data(),true); layer("e3",e2.data(),e3.data(),true);
    layer("e4",e3.data(),e4.data(),true); layer("e5",e4.data(),e5.data(),true); layer("e6",e5.data(),e6.data(),true); layer("pc",e6.data(),pc.data(),true); layer("sc",e0.data(),sc.data(),true);
    const int W8=NW/8; for(int f=0;f<24;f++) for(int i=0;i<NW;i++) mm[(size_t)f*NW+i]=sc[(size_t)f*NW+i]+pc[(size_t)f*W8+i/8];
    layer("out",mm.data(),ob.data(),false);
    float hb16[2048]; memcpy(hb16,ob.data()+CTX,2048*4);
    itp.run(hb16,2048,hb48);   // base band 0..7.8 kHz at 48 kHz (gain R already applied)
    static const float md[3]={2.f,-1.f,-1.f};
    for(int i=0;i<2048*3;i++){ float v=hb48[i]*md[(ph+i)%3]; v=(float)hp2.run(hp1.run(v)); v=(float)lp2.run(lp1.run(v)); v*=(float)gain; hb48[i]=(float)(clip*tanh(v/clip)); }   // soft limit: clicks must not turn into piercing high-band bursts
    ph=(ph+2048*3)%3; ms=now_ms()-t0; }
  // delay the main path by delay48 samples and add the regenerated band
  void mix(float* up,const float* hb48,size_t n){ for(size_t i=0;i<n;i++){ float d=dl[dpos]; dl[dpos]=up[i]; dpos=(dpos+1)%dl.size(); up[i]=d+hb48[i]; } }
  void reset(){ std::fill(hist.begin(),hist.end(),0.f); std::fill(dl.begin(),dl.end(),0.f); dpos=0; }
};

// ---------- denoising pipeline: graph-rate samples in -> graph-rate samples out
struct Pipeline {
  int R; HybridEngine eng; Decimator dec; Interpolator itp; Ring rin, rout; std::atomic<bool> run{true}; std::thread th;
  // in_skip: graph-rate input samples dropped from the model path while catching up; the raw copy for the air band must skip them too
  std::atomic<long> underruns{0}, overruns{0}, frames{0}, air_miss{0}, in_skip{0}; std::atomic<double> last_ms{0}; std::vector<float> scratch;
  double agc_target_db=-30, agc_max_db=15; bool agc=false; double gain=1.0; std::atomic<long> skipped{0}; double dry_db=-100; float dry_tail[640]={0}; Dereverb drv; Declick dcl; VadGate vad; BwePath bwe; int bwe_extra=0;
  // input leveller (before the model): slow gain towards a target frame RMS so that stepping away from the microphone changes the level less
  double pre_target=0, pre_max=15, pre_floor=-58; bool pre_on=false; double pgain=1.0; std::atomic<float> pgain_a{1.f};
  // restore stage: the model works at 16 kHz and thins the lows, so the band above 8 kHz comes back from the aligned input (gated by the denoised signal) and the lows get a shelf
  double air_db=-100, low_db=0, low_hz=250; Biquad hp1,hp2,lows; std::vector<float> dryr; std::atomic<size_t> wsamp{0}, rsamp{0}; size_t adelay=0; double aenv=0;
  std::atomic<double> last_pull_ms{0}; size_t prefill_n=0; bool idle=false; bool fresh=true;
  // clock-drift servo: the capture and playback clocks differ by ~100-200 ppm, so the output queue would creep up or drain; its slow average is held at the level seen after the first listener
  double sv_avg=0, sv_ref=-1, sv_acc=0; long sv_calls=0; std::atomic<float> sv_ppm{0}; std::atomic<long> backlog_drops{0}, in_drops{0}; std::atomic<double> backlog_ms{0};
  // distance compensation: a quiet voice (speaker far from the microphone) loses lows and highs, so shelves follow the slowly tracked voice level
  double dc_b=0, dc_t=0, dc_ref=-31, dc_range=10, dc_lv=-80, dc_ts=0, dc_last=-1, dc_hold_ms=1000; int dc_quiet=0; Biquad dc_hp, dc_lo, dc_hi; std::atomic<float> dc_tgt{0};
  void setup_restore(size_t prefill,int rate){ if(air_db>-90){ adelay=prefill+(size_t)640*R+(size_t)2*(32*R)*1+(drv.on?(size_t)(Dereverb::NF-Dereverb::HOP)*R:0)+(size_t)bwe_extra; dryr.assign(1<<17,0.f); hp1.highpass(rate,8000,0.541); hp2.highpass(rate,8000,1.307); } if(low_db!=0) lows.lowshelf(rate,low_hz,low_db); dc_hp.highpass(16000,150,0.707); }
  Pipeline(int r,size_t out_cap):R(r),dec(r),itp(r),rin(1<<17),rout(out_cap),scratch(16384){}
  // realtime side: n samples in, n samples out (silence while the pipeline has nothing yet)
  // capture side (realtime): n graph-rate samples in
  void push_in(const float* in,size_t n){
    std::vector<float>& tmp=scratch; if(tmp.size()<n) tmp.resize(n); size_t m=dec.run(in,n,tmp.data()); if(rin.push(tmp.data(),m)<m) overruns++;
    if(air_db>-90){ size_t w=wsamp.load(std::memory_order_relaxed); for(size_t i=0;i<n;i++) dryr[(w+i)&(dryr.size()-1)]=hp2.run(hp1.run(in[i])); wsamp.store(w+n,std::memory_order_release); } }
  // playback side (realtime): n graph-rate samples out (silence while the pipeline has nothing yet)
  void pull_out(float* out,size_t n){
    last_pull_ms.store(now_ms(),std::memory_order_relaxed);
    if(fresh){ fresh=false; // first listener: whatever was produced before it appeared is a standing backlog (extra latency), drop it down to the cushion; the output counter counts the dropped samples as consumed
      sv_ref=-1; sv_calls=0; sv_acc=0; sv_avg=(double)prefill_n; size_t q=rout.size(); if(q>prefill_n){ size_t drop=q-prefill_n; float t[4096]; while(drop){ size_t m=std::min<size_t>(drop,4096); size_t g=rout.pop(t,m); if(!g) break; drop-=g; rsamp.store(rsamp.load(std::memory_order_relaxed)+g,std::memory_order_relaxed); } } }
    { size_t q0=rout.size(), slack=(size_t)(0.2*16000.0*R); if(prefill_n&&q0>prefill_n+slack){ size_t drop=q0-prefill_n; float t[4096]; size_t dropped=0; while(drop){ size_t m=std::min<size_t>(drop,4096); size_t g=rout.pop(t,m); if(!g) break; drop-=g; dropped+=g; } rsamp.store(rsamp.load(std::memory_order_relaxed)+dropped,std::memory_order_relaxed); sv_ref=-1; sv_calls=0; sv_acc=0; sv_avg=(double)prefill_n; backlog_drops++; backlog_ms=dropped*1000.0/(16000.0*R); } } // recovery after a stall: drop the old part of the output backlog
    int sv_extra=0; { double q=(double)rout.size(); sv_avg+=(q-sv_avg)*0.002; if(++sv_calls==700) sv_ref=(double)prefill_n-0.5*FRAME_SAMPLES*R; /* steady level: the cushion minus half a frame of batching */
      if(sv_ref>=0){ double err_ms=(sv_avg-sv_ref)*1000.0/(16000.0*R); double ppm=std::min(1500.0,std::max(-1500.0,err_ms*30.0)); sv_ppm.store((float)ppm,std::memory_order_relaxed);
        sv_acc+=(double)n*ppm*1e-6; if(sv_acc>=1){ sv_extra=1; sv_acc-=1; } else if(sv_acc<=-1){ sv_extra=-1; sv_acc+=1; } } }
    size_t want=(sv_extra<0&&n>1)?n-1:n, got=rout.pop(out,want);
    if(got<want){ memset(out+got,0,(want-got)*4); underruns++; }
    if(want<n) out[n-1]=out[n-2]; // servo: repeat one sample, the queue grows by one
    if(sv_extra>0){ float d; got+=rout.pop(&d,1); } // servo: skip one sample, the queue shrinks by one
    if(low_db!=0) for(size_t i=0;i<n;i++) out[i]=lows.run(out[i]);
    if(air_db>-90){ const float g=(float)pow(10.0,air_db/20); const double aa=1-exp(-1.0/(0.005*16000*R)), ar=1-exp(-1.0/(0.08*16000*R)); const size_t w=wsamp.load(std::memory_order_acquire), rs=rsamp.load(std::memory_order_relaxed), msk=dryr.size()-1; const long sk=in_skip.load(std::memory_order_relaxed);
      long miss=0;
      for(size_t i=0;i<n;i++){ long kk=(long)(rs+std::min(i,got))+sk-(long)adelay; float d=0; const bool ok=kk>=0 && (size_t)kk<w && w-(size_t)kk<dryr.size(); if(kk>=0 && !ok) miss++; if(ok) d=dryr[(size_t)kk&msk]*pgain_a.load(std::memory_order_relaxed);
        double a=fabs(out[i]); aenv+=(a-aenv)*(a>aenv?aa:ar); float gate=(float)std::min(1.0,aenv/0.004); out[i]+=g*gate*d; }
      if(miss) air_miss+=miss; }
    if(dc_b!=0||dc_t!=0){ float t=dc_tgt.load(std::memory_order_relaxed); if(fabsf(t-(float)dc_last)>0.01f){ dc_lo.lowshelf(16000.0*R,150,t*dc_b); dc_hi.highshelf(16000.0*R,3000,t*dc_t); dc_last=t; } for(size_t i=0;i<n;i++) out[i]=dc_hi.run(dc_lo.run(out[i])); }
    rsamp.store(rsamp.load(std::memory_order_relaxed)+got,std::memory_order_relaxed); } // only really consumed samples advance the alignment, an underrun must not shift the air band
  void block(const float* in,float* out,size_t n){ push_in(in,n); pull_out(out,n); } // offline test
  // worker thread: nobody reads the output -> drop input, reset state and re-arm the cushion, so the next listener starts cleanly
  void go_idle(){ float t[4096]; fresh=true; while(rin.pop(t,4096)); rsamp.store(wsamp.load(std::memory_order_acquire),std::memory_order_relaxed); /* idle: keep the output counter on the input counter, so the first listener after a long sleep starts aligned */ if(!idle){ idle=true; while(rout.pop(t,4096)); std::vector<float> z(prefill_n,0.f); rout.push(z.data(),z.size()); eng.reset_state(); if(vad.on) vad.reset(); if(bwe.on) bwe.reset(); gain=1.0; aenv=0; } }
  // slow makeup gain towards a target RMS on frames that contain speech-level signal; soft limiter at the end
  void apply_agc(float* y){
    double e=0; for(int i=0;i<FRAME_SAMPLES;i++) e+=(double)y[i]*y[i]; double rms_db=10*log10(e/FRAME_SAMPLES+1e-12);
    if(rms_db>-60){ double want=std::min(std::max(agc_target_db-rms_db,0.0),agc_max_db); double g=pow(10.0,want/20); gain+=(g-gain)*(g<gain?0.5:0.15); } // fast down, slow up
    else gain+=(1.0-gain)*0.05;
    for(int i=0;i<FRAME_SAMPLES;i++){ double v=y[i]*gain; y[i]=(float)(fabs(v)<0.8?v:copysign(0.8+0.2*tanh((fabs(v)-0.8)/0.2),v)); } }
  // worker side: process one frame if enough input is queued
  bool step(){
    if(rin.size()<(size_t)FRAME_SAMPLES) return false; float x[FRAME_SAMPLES], y[FRAME_SAMPLES];
    if(rin.size()>(size_t)(4*FRAME_SAMPLES)){ size_t extra=rin.size()-(size_t)(2*FRAME_SAMPLES); float tmp[FRAME_SAMPLES]; while(extra>=(size_t)FRAME_SAMPLES){ rin.pop(tmp,FRAME_SAMPLES); extra-=FRAME_SAMPLES; in_skip+=(long)FRAME_SAMPLES*R; } in_drops++; } // catching up after a stall
    rin.pop(x,FRAME_SAMPLES);
    float mx=0; for(int i=0;i<FRAME_SAMPLES;i++) mx=std::max(mx,fabsf(x[i])); if(vad.on) vad.run(x);
    if(dc_b!=0||dc_t!=0){ double e=0; for(int i=0;i<FRAME_SAMPLES;i++){ float v=dc_hp.run(x[i]); e+=(double)v*v; } double rdb=10*log10(e/FRAME_SAMPLES+1e-12); dc_lv=std::max(rdb,dc_lv-0.2); if(rdb>-50) dc_quiet=0; else if(dc_quiet<1000) dc_quiet++; double tt=dc_quiet*FRAME_MS>dc_hold_ms?0.0:std::min(1.0,std::max(0.0,(dc_ref-dc_lv)/dc_range)); dc_ts+=(tt-dc_ts)*(tt<dc_ts?0.5:0.1); dc_tgt.store((float)dc_ts,std::memory_order_relaxed); }
    if(pre_on&&mx>=1e-6f){ double e=0; for(int i=0;i<FRAME_SAMPLES;i++) e+=(double)x[i]*x[i]; double rdb=10*log10(e/FRAME_SAMPLES+1e-12);
      if(rdb>pre_floor){ double want=std::min(std::max(pre_target-rdb,0.0),pre_max), g=pow(10.0,want/20); pgain+=(g-pgain)*(g<pgain?0.5:0.12); }
      else pgain+=(1.0-pgain)*0.02;
      static float pg_prev=1.f; float g0=pg_prev, g1=(float)pgain; for(int i=0;i<FRAME_SAMPLES;i++){ float gg=g0+(g1-g0)*(float)i/FRAME_SAMPLES; float v=x[i]*gg; x[i]=fabsf(v)<0.9f?v:copysignf(0.9f+0.1f*tanhf((fabsf(v)-0.9f)/0.1f),v); } pg_prev=g1; pgain_a.store(g1,std::memory_order_relaxed); }
    if(mx<1e-6f){ memset(y,0,sizeof y); skipped++; last_ms=0; } // digital silence: nothing to denoise, skip the network
    else { double t0=now_ms(); eng.process(x,y); last_ms=now_ms()-t0; frames++; if(last_ms>100){ static int nslow=0; if(nslow++<300) fprintf(stderr,"nsfilter: slow frame %.0f ms (cpu segments %.0f, gna %.0f)\n",(double)last_ms,eng.c_ms,eng.g_ms); }
      // parallel dry path: the model removes quiet speech together with the noise, so add the original back, aligned by the model delay (640 samples)
      if(dry_db>-90){ const float k=(float)pow(10.0,dry_db/20); for(int i=0;i<FRAME_SAMPLES;i++) y[i]+=k*(i<640?dry_tail[i]:x[i-640]); }
      if(agc) apply_agc(y); }
    memcpy(dry_tail,x+FRAME_SAMPLES-640,sizeof dry_tail);
    if(dcl.on) dcl.run(y,FRAME_SAMPLES);
    if(drv.on){ float t[FRAME_SAMPLES]; drv.run(y,t,FRAME_SAMPLES); memcpy(y,t,sizeof t); } if(vad.on) vad.apply(y,640+(drv.on?(int)(Dereverb::NF-Dereverb::HOP):0));
    std::vector<float> up((size_t)FRAME_SAMPLES*R); itp.run(y,FRAME_SAMPLES,up.data()); if(bwe.on){ std::vector<float> hb((size_t)FRAME_SAMPLES*R); bwe.process(y,hb.data()); bwe.mix(up.data(),hb.data(),up.size()); } if(rout.push(up.data(),up.size())<up.size()) overruns++; return true; }
  void start(){ last_pull_ms=now_ms(); th=std::thread([this]{ rt_thread_fifo(); while(run){ if(now_ms()-last_pull_ms.load()>1500){ go_idle(); std::this_thread::sleep_for(std::chrono::milliseconds(50)); continue; } idle=false; if(!step()) std::this_thread::sleep_for(std::chrono::milliseconds(2)); } }); }
  void stop(){ run=false; if(th.joinable()) th.join(); }
};

// ---------- PipeWire glue
struct App { pw_main_loop* loop; pw_stream *cap,*play; Pipeline* pl; };
static void cap_process(void* d){ App* a=(App*)d; pw_buffer* b=pw_stream_dequeue_buffer(a->cap); if(!b) return; spa_data* sd=&b->buffer->datas[0];
  if(sd->data&&sd->chunk->size) a->pl->push_in((const float*)((uint8_t*)sd->data+sd->chunk->offset),sd->chunk->size/4); pw_stream_queue_buffer(a->cap,b); }
static void play_process(void* d){ App* a=(App*)d; pw_buffer* b=pw_stream_dequeue_buffer(a->play); if(!b) return; spa_data* sd=&b->buffer->datas[0]; if(!sd->data){ pw_stream_queue_buffer(a->play,b); return; }
  size_t n=sd->maxsize/4; if(b->requested&&b->requested<n) n=b->requested; static int dbg=0; if(getenv("NSF_DEBUG")&&dbg++<5) fprintf(stderr,"play: requested %lu maxsize %u n %zu\n",(unsigned long)b->requested,sd->maxsize,n); a->pl->pull_out((float*)sd->data,n); sd->chunk->offset=0; sd->chunk->stride=4; sd->chunk->size=n*4; pw_stream_queue_buffer(a->play,b); }
static void on_signal(void* d,int){ pw_main_loop_quit(((App*)d)->loop); }

int main(int argc,char** argv){
  double vad_hi=-1, vad_min=-200; std::string bwe_path; double bwe_gain=2.0, bwe_clip=0.08; int bwe_delay=490; std::string vad_path; double vad_thr=0.15, vad_hang=256, vad_depth=-30, vad_att=8, vad_rel=120; double pre_max_db=15, dc_bass=0, dc_treb=0, dc_ref_db=-31, dc_range_db=10, dc_hold=1000; std::string bundle,name="gna-denoise",capture,source="gna_mic",desc="GNA denoised microphone",fin,fout; int rate=48000,threads=0; double latency=320; bool file=false, agc_on=false; double agc_t=-30, agc_m=15, dry=-100, air=-100, lows_db=0, drv_rt=0, drv_over=1.0, dcl_db=0, pre_db=0;
  for(int i=1;i<argc;i++){ std::string a=argv[i]; auto nx=[&]{ if(i+1>=argc){ fprintf(stderr,"missing value for %s\n",a.c_str()); exit(1);} return std::string(argv[++i]); };
    if(a=="--bundle") bundle=nx(); else if(a=="--rate") rate=atoi(nx().c_str()); else if(a=="--threads") threads=atoi(nx().c_str()); else if(a=="--name") name=nx();
    else if(a=="--bwe") bwe_path=nx(); else if(a=="--bwe-gain") bwe_gain=atof(nx().c_str()); else if(a=="--bwe-clip") bwe_clip=atof(nx().c_str()); else if(a=="--bwe-delay") bwe_delay=atoi(nx().c_str()); else if(a=="--vad") vad_path=nx(); else if(a=="--vad-thr") vad_thr=atof(nx().c_str()); else if(a=="--vad-open-thr") vad_hi=atof(nx().c_str()); else if(a=="--vad-min-db") vad_min=atof(nx().c_str()); else if(a=="--vad-hang-ms") vad_hang=atof(nx().c_str()); else if(a=="--vad-depth-db") vad_depth=atof(nx().c_str()); else if(a=="--vad-attack-ms") vad_att=atof(nx().c_str()); else if(a=="--vad-release-ms") vad_rel=atof(nx().c_str()); else if(a=="--capture") capture=nx(); else if(a=="--source") source=nx(); else if(a=="--description") desc=nx(); else if(a=="--latency-ms") latency=atof(nx().c_str()); else if(a=="--agc-target-db") agc_t=atof(nx().c_str()); else if(a=="--max-gain-db") agc_m=atof(nx().c_str()); else if(a=="--dry-db") dry=atof(nx().c_str()); else if(a=="--air-db") air=atof(nx().c_str()); else if(a=="--low-shelf-db") lows_db=atof(nx().c_str()); else if(a=="--dereverb") drv_rt=atof(nx().c_str()); else if(a=="--dereverb-over") drv_over=atof(nx().c_str()); else if(a=="--rt"){ g_rt=true; g_rt_prio=atoi(nx().c_str()); } else if(a=="--pre-max-db") pre_max_db=atof(nx().c_str()); else if(a=="--dist-comp"){ std::string v=nx(); dc_bass=atof(v.c_str()); size_t c=v.find(','); dc_treb=c==std::string::npos?0:atof(v.c_str()+c+1); } else if(a=="--dist-ref") dc_ref_db=atof(nx().c_str()); else if(a=="--dist-range") dc_range_db=atof(nx().c_str()); else if(a=="--dist-hold-ms") dc_hold=atof(nx().c_str()); else if(a=="--pre-agc"){ pre_db=atof(nx().c_str()); } else if(a=="--declick"){ dcl_db=atof(nx().c_str()); } else if(a=="--agc") agc_on=true; else if(a=="--file"){ file=true; fin=nx(); fout=nx(); }
    else { fprintf(stderr,"unknown option %s\n",a.c_str()); return 1; } }
  if(bundle.empty()||rate<16000||rate%16000){ fprintf(stderr,"usage: nsfilter --bundle DIR --capture NODE --source NAME [--description TEXT] [--rate N*16000] [--threads N] [--latency-ms MS] | --file in.f32 out.f32\n"); return 1; }
  int R=rate/16000; size_t prefill=(size_t)(latency*1e-3*rate);
  if(file){ // offline: synchronous, big output ring, no prefill
    auto b=rdfile(fin); size_t n=b.size()/4; const float* x=(const float*)b.data(); Pipeline pl(R,(n/R+4*FRAME_SAMPLES)*R+(1<<16)); pl.dry_db=dry; pl.dc_b=dc_bass; pl.dc_t=dc_treb; pl.dc_ref=dc_ref_db; pl.dc_range=dc_range_db; pl.dc_hold_ms=dc_hold; if(pre_db<0){ pl.pre_on=true; pl.pre_target=pre_db; pl.pre_max=pre_max_db; } if(dcl_db>0){ pl.dcl.on=true; pl.dcl.thr_db=dcl_db; } pl.air_db=air; pl.low_db=lows_db; if(drv_rt>0) pl.drv.init(drv_rt,drv_over,-15,40); if(!bwe_path.empty()) pl.bwe_extra=bwe_delay; pl.setup_restore(0,rate); pl.agc=agc_on; pl.agc_target_db=agc_t; pl.agc_max_db=agc_m; if(!pl.eng.open(bundle,threads)) return 2; if(!bwe_path.empty() && !pl.bwe.open(bwe_path,bwe_gain,bwe_delay)) return 2; if(!bwe_path.empty()) pl.bwe.clip=bwe_clip; if(!vad_path.empty() && !pl.vad.open(pl.eng.core,vad_path,vad_thr,vad_hang,vad_depth,vad_att,vad_rel)) return 2; if(!vad_path.empty()){ pl.vad.thr_hi=vad_hi; pl.vad.min_db=vad_min; }
    std::vector<float> y(n); const size_t CH=1024; std::vector<float> o(CH); size_t produced=0; std::vector<float> all; std::vector<double> ft;
    for(size_t i=0;i+CH<=n;i+=CH){ pl.block(x+i,o.data(),CH); all.insert(all.end(),o.begin(),o.end()); while(pl.step()) ft.push_back(pl.last_ms); }
    // flush the output produced by the last frames (the zeros returned meanwhile are removed by the delay alignment below)
    std::vector<float> rest(pl.rout.size()); pl.rout.pop(rest.data(),rest.size()); all.insert(all.end(),rest.begin(),rest.end()); (void)produced;
    FILE* f=fopen(fout.c_str(),"wb"); fwrite(all.data(),4,all.size(),f); fclose(f); std::sort(ft.begin(),ft.end());
    printf("offline: %zu in, %zu out samples, %zu frames, median frame %.1f ms, underruns(expected during warmup) %ld\n",n,all.size(),ft.size(),ft.empty()?0.0:ft[ft.size()/2],pl.underruns.load()); return 0; }

  pw_init(&argc,&argv); rt_thread_nice(); Pipeline pl(R,(size_t)rate*2); pl.dry_db=dry; pl.dc_b=dc_bass; pl.dc_t=dc_treb; pl.dc_ref=dc_ref_db; pl.dc_range=dc_range_db; pl.dc_hold_ms=dc_hold; if(pre_db<0){ pl.pre_on=true; pl.pre_target=pre_db; pl.pre_max=pre_max_db; } if(dcl_db>0){ pl.dcl.on=true; pl.dcl.thr_db=dcl_db; } pl.air_db=air; pl.low_db=lows_db; if(drv_rt>0) pl.drv.init(drv_rt,drv_over,-15,40); if(!bwe_path.empty()) pl.bwe_extra=bwe_delay; pl.setup_restore(prefill,rate); pl.prefill_n=prefill; pl.agc=agc_on; pl.agc_target_db=agc_t; pl.agc_max_db=agc_m; if(!pl.eng.open(bundle,threads)) return 2; if(!bwe_path.empty() && !pl.bwe.open(bwe_path,bwe_gain,bwe_delay)) return 2; if(!bwe_path.empty()) pl.bwe.clip=bwe_clip; if(!vad_path.empty() && !pl.vad.open(pl.eng.core,vad_path,vad_thr,vad_hang,vad_depth,vad_att,vad_rel)) return 2; if(!vad_path.empty()){ pl.vad.thr_hi=vad_hi; pl.vad.min_db=vad_min; }
  { std::vector<float> z(FRAME_SAMPLES,0.f),y(FRAME_SAMPLES); pl.eng.process(z.data(),y.data()); pl.eng.reset_state(); } // warm-up
  { std::vector<float> zeros(prefill,0.f); pl.rout.push(zeros.data(),zeros.size()); }
  App app{}; app.pl=&pl; app.loop=pw_main_loop_new(nullptr);
  pw_loop_add_signal(pw_main_loop_get_loop(app.loop),SIGINT,on_signal,&app); pw_loop_add_signal(pw_main_loop_get_loop(app.loop),SIGTERM,on_signal,&app);
  char lat[64]; snprintf(lat,sizeof lat,"512/%d",rate); std::string grp="nsfilter-"+name;
  static pw_stream_events cev{}, pev{}; cev.version=PW_VERSION_STREAM_EVENTS; cev.process=cap_process; pev.version=PW_VERSION_STREAM_EVENTS; pev.process=play_process;
  pw_properties* cp=pw_properties_new(PW_KEY_MEDIA_TYPE,"Audio",PW_KEY_MEDIA_CATEGORY,"Capture",PW_KEY_MEDIA_ROLE,"Communication",PW_KEY_NODE_NAME,(name+"-capture").c_str(),PW_KEY_NODE_DESCRIPTION,(desc+" (input)").c_str(),PW_KEY_NODE_GROUP,grp.c_str(),PW_KEY_NODE_LATENCY,lat,"stream.dont-remix","true",nullptr);
  if(!capture.empty()) pw_properties_set(cp,PW_KEY_TARGET_OBJECT,capture.c_str());
  pw_properties* pp=pw_properties_new(PW_KEY_MEDIA_TYPE,"Audio",PW_KEY_MEDIA_CLASS,"Audio/Source",PW_KEY_NODE_NAME,source.c_str(),PW_KEY_NODE_DESCRIPTION,desc.c_str(),PW_KEY_NODE_GROUP,grp.c_str(),PW_KEY_NODE_LATENCY,lat,PW_KEY_AUDIO_CHANNELS,"1","audio.position","MONO",nullptr);
  app.cap=pw_stream_new_simple(pw_main_loop_get_loop(app.loop),(name+"-capture").c_str(),cp,&cev,&app);
  app.play=pw_stream_new_simple(pw_main_loop_get_loop(app.loop),source.c_str(),pp,&pev,&app);
  uint8_t pb[1024]; spa_pod_builder bld=SPA_POD_BUILDER_INIT(pb,sizeof pb); spa_audio_info_raw info{}; info.format=SPA_AUDIO_FORMAT_F32; info.channels=1; info.rate=rate; info.position[0]=SPA_AUDIO_CHANNEL_MONO;
  const spa_pod* params[1]={spa_format_audio_raw_build(&bld,SPA_PARAM_EnumFormat,&info)};
  if(pw_stream_connect(app.cap,PW_DIRECTION_INPUT,PW_ID_ANY,(pw_stream_flags)(PW_STREAM_FLAG_AUTOCONNECT|PW_STREAM_FLAG_MAP_BUFFERS|PW_STREAM_FLAG_RT_PROCESS),params,1)<0){ fprintf(stderr,"cannot connect the capture stream\n"); return 3; }
  if(pw_stream_connect(app.play,PW_DIRECTION_OUTPUT,PW_ID_ANY,(pw_stream_flags)(PW_STREAM_FLAG_MAP_BUFFERS|PW_STREAM_FLAG_RT_PROCESS),params,1)<0){ fprintf(stderr,"cannot connect the playback stream\n"); return 3; }
  pl.start(); printf("nsfilter: %s -> virtual microphone '%s' at %d Hz, latency cushion %.0f ms\n",capture.empty()?"default source":capture.c_str(),source.c_str(),rate,latency); fflush(stdout);
  std::thread rep([&]{ long lu=0; while(pl.run){ for(int i=0;i<100&&pl.run;i++) std::this_thread::sleep_for(std::chrono::milliseconds(100)); static int tick=0; if(++tick%6==0){ double t0s=now_ms(); fprintf(stderr,"nsfilter: stat rout=%.0f ms rin=%.0f ms frames=%ld underruns=%ld overruns=%ld distT=%.2f frame=%.0f ms servo=%+.0f ppm drops out=%ld in=%ld cpu=%.0f gna=%.0f ms\n",pl.rout.size()*1000.0/rate,pl.rin.size()*1000.0/16000/ (double)1,pl.frames.load(),pl.underruns.load(),pl.overruns.load(),pl.dc_ts,pl.last_ms.load(),(double)pl.sv_ppm.load(),pl.backlog_drops.load(),pl.in_drops.load(),pl.eng.c_ms,pl.eng.g_ms);  (void)t0s; } static long lm=0; long m=pl.air_miss; if(m!=lm){ fprintf(stderr,"nsfilter: air alignment lost for %ld samples\n",m-lm); lm=m; } long u=pl.underruns; if(u!=lu){ fprintf(stderr,"nsfilter: underruns %ld overruns %ld last frame %.1f ms\n",u,pl.overruns.load(),pl.last_ms.load()); lu=u; } } });
  pw_main_loop_run(app.loop); pl.stop(); rep.join(); pw_stream_destroy(app.cap); pw_stream_destroy(app.play); pw_main_loop_destroy(app.loop); pw_deinit(); return 0; }
