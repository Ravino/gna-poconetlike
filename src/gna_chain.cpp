// gna_chain N H W C seconds [sw]
// N chained 3x3 conv layers (C->C, pad 1,1, int16 in/out, fused leaky-ReLU PWL) in ONE Gna2 model / one request.
// Verifies hardware output against the software path (bit-exact) and measures per-request time.
#include "gna2-api.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>
static void* customAlloc(uint32_t n){ return malloc(n); }
static void chk(Gna2Status s,const char*w){ if(s!=Gna2StatusSuccess){ uint32_t sz=Gna2StatusGetMaxMessageLength(); std::unique_ptr<char[]> m(new char[sz]()); Gna2StatusGetMessage(s,m.get(),sz); fprintf(stderr,"FAIL %s: %s\n",w,m.get()); exit(2);} }
static bool I8(){ return getenv("I8")!=nullptr; }
static bool W8(){ return getenv("W8")!=nullptr; }
static uint32_t up64(uint32_t x){ return Gna2RoundUpTo64(x); }
int main(int argc,char**argv){
  int N=atoi(argv[1]); uint32_t H=atoi(argv[2]),W=atoi(argv[3]),C=atoi(argv[4]); double secs=atof(argv[5]);
  uint32_t n; chk(Gna2DeviceGetCount(&n),"count"); uint32_t dev=n-1; chk(Gna2DeviceOpen(dev),"open");
  int PWv=getenv("PW")?atoi(getenv("PW")):0; std::vector<uint32_t> win(N+1); for(int l=0;l<=N;l++) win[l]= PWv? W : W+2*(N-l);
  size_t act=(size_t)H*win[0]*C; uint32_t sAct=up64(act*4), sW=up64(C*9*C*2), sB=up64(C*4), sP=up64(2*sizeof(Gna2PwlSegment));
  size_t total=(size_t)(N+1)*sAct + (size_t)N*(sW+sB+sP) + 4096*2; uint32_t got; void* mem; chk(Gna2MemoryAlloc((uint32_t)(Gna2RoundUp(total,4096)),&got,&mem),"alloc");
  uint8_t* p=(uint8_t*)mem; std::mt19937 rng(1);
  std::vector<int16_t*> a(N+1); for(int i=0;i<=N;i++){ a[i]=(int16_t*)p; p+=sAct; }
  if(I8()){ int8_t* q=(int8_t*)a[0]; for(size_t i=0;i<act;i++) q[i]=(int8_t)((int)(rng()%61)-30);} else for(size_t i=0;i<act;i++) a[0][i]=(int16_t)((int)(rng()%2001)-1000);
  std::vector<int16_t*> w(N); std::vector<int32_t*> b(N); std::vector<Gna2PwlSegment*> ps(N);
  for(int l=0;l<N;l++){
    w[l]=(int16_t*)p; p+=sW; if(W8()){ int8_t* q=(int8_t*)w[l]; for(size_t i=0;i<(size_t)C*9*C;i++) q[i]=(int8_t)((int)(rng()%41)-20);} else for(size_t i=0;i<(size_t)C*9*C;i++) w[l][i]=(int16_t)((int)(rng()%41)-20);
    b[l]=(int32_t*)p; p+=sB; for(uint32_t i=0;i<C;i++) b[l][i]=(int32_t)((int)(rng()%2001)-1000);
    ps[l]=(Gna2PwlSegment*)p; p+=sP;
    // leaky ReLU 0.01, accumulator -> int16 with gain m = Slope/2^24 (xBase low bits = shift code)
    // acc is O(1e5..1e6) here; m ~ 1/64 keeps outputs in int16 range
    const int32_t X0=-(1<<24); double g=1.0/(I8()?4096.0:(getenv("GD")?atof(getenv("GD")):64.0)); int posSlope=(int)(g*(1<<16)); int negSlope=(int)(0.01*g*(1<<24));
    ps[l][0].xBase=(X0&~3)|2; ps[l][0].Slope=(int16_t)negSlope; ps[l][0].yBase=(int16_t)((double)X0*0.01*g);
    ps[l][1].xBase=0|1; ps[l][1].Slope=(int16_t)posSlope; ps[l][1].yBase=0;
  }
  std::vector<Gna2Tensor> tin(N),tout(N),tw(N),tb(N),tact(N); std::vector<Gna2Shape> stride(N),pad(N); std::vector<Gna2Operation> ops(N); std::vector<void**> params(N);
  for(int l=0;l<N;l++){
    tin[l]=Gna2TensorInit4D(1,H,win[l],C,I8()?Gna2DataTypeInt8:Gna2DataTypeInt16,a[l]); tout[l]=Gna2TensorInit4D(1,H,win[l+1],C,(getenv("OUT32")&&l==N-1)||(getenv("ACT")&&atoi(getenv("ACT"))==0)?Gna2DataTypeInt32:(I8()?Gna2DataTypeInt8:Gna2DataTypeInt16),a[l+1]);
    tw[l]=Gna2TensorInit4D(C,3,3,C,W8()?Gna2DataTypeInt8:Gna2DataTypeInt16,w[l]); tb[l]=Gna2TensorInit1D(C,Gna2DataTypeInt32,b[l]); tact[l]=(getenv("ACT")&&atoi(getenv("ACT"))==0)?Gna2TensorInitDisabled():Gna2TensorInitActivation(getenv("NSEG")?atoi(getenv("NSEG")):2,ps[l]);
    stride[l]=Gna2ShapeInit2D(1,1); pad[l]=Gna2ShapeInit2D(1,PWv);
    ops[l]={}; chk(Gna2OperationInitConvolution(&ops[l],customAlloc,&tin[l],&tout[l],&tw[l],&tb[l],&tact[l],&stride[l],nullptr),"initconv");
    params[l]=(void**)customAlloc(sizeof(void*)*6); for(int i=0;i<6;i++) params[l][i]=nullptr; params[l][0]=&stride[l]; params[l][5]=&pad[l]; ops[l].NumberOfParameters=6; ops[l].Parameters=params[l];
  }
  Gna2Model model{(uint32_t)N,ops.data()}; uint32_t mid; chk(Gna2ModelCreate(dev,&model,&mid),"model");
  { Gna2ModelError me{}; Gna2ModelGetLastError(&me); std::vector<char> mb(Gna2ModelErrorGetMaxMessageLength()+1,0); Gna2ModelErrorGetMessage(&me,mb.data(),(uint32_t)mb.size()); if(me.Reason!=Gna2ErrorTypeNone||me.Value) fprintf(stderr,"model note: %s\n",mb.data()); }
  auto run=[&](Gna2AccelerationMode mode,std::vector<int16_t>&out){
    uint32_t cfg; chk(Gna2RequestConfigCreate(mid,&cfg),"cfg"); chk(Gna2RequestConfigSetOperandBuffer(cfg,0,0,a[0]),"in"); chk(Gna2RequestConfigSetOperandBuffer(cfg,N-1,1,a[N]),"out");
    chk(Gna2RequestConfigSetAccelerationMode(cfg,mode),"accel"); uint32_t rid; chk(Gna2RequestEnqueue(cfg,&rid),"enq"); chk(Gna2RequestWait(rid,60000),"wait");
    out.assign(a[N],a[N]+(size_t)H*win[N]*C); Gna2RequestConfigRelease(cfg); };
  std::vector<int16_t> hw,sw; memset(a[N],0,sAct); run(Gna2AccelerationModeHardware,hw); memset(a[N],0,sAct); run(Gna2AccelerationModeSoftware,sw);
  size_t actO=(size_t)H*win[N]*C; size_t bad=0; int maxd=0; for(size_t i=0;i<actO;i++){ int d=abs((int)hw[i]-(int)sw[i]); if(d) bad++; if(d>maxd) maxd=d; }
  int nz=0,sat=0; for(size_t i=0;i<actO;i++){ if(hw[i]) nz++; if(hw[i]==32767||hw[i]==-32768) sat++; }
  printf("chain N=%d H=%u W=%u C=%u: hw-vs-sw mismatches=%zu/%zu maxdiff=%d (nonzero %d, saturated %d)\n",N,H,W,C,bad,actO,maxd,nz,sat);
  // timing (hardware only)
  uint32_t cfg; chk(Gna2RequestConfigCreate(mid,&cfg),"cfg"); chk(Gna2RequestConfigSetOperandBuffer(cfg,0,0,a[0]),"in"); chk(Gna2RequestConfigSetOperandBuffer(cfg,N-1,1,a[N]),"out"); chk(Gna2RequestConfigSetAccelerationMode(cfg,Gna2AccelerationModeHardware),"accel");
  long it=0; auto t0=std::chrono::steady_clock::now(); double el=0;
  while(el<secs){ uint32_t rid; chk(Gna2RequestEnqueue(cfg,&rid),"enq"); chk(Gna2RequestWait(rid,60000),"wait"); it++; el=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); }
  printf("  hardware: %.0f requests/s, %.1f us/request, %.1f us/layer\n",it/el,el/it*1e6,el/it*1e6/N);
  Gna2MemoryFree(mem); Gna2DeviceClose(dev); return 0; }
