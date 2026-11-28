// gna_bench H W C F PH PW in.bin w.bin seconds: loop one 3x3 conv on GNA hardware for N seconds; prints iterations, wall, cpu-time.
#include "gna2-api.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <memory>
#include <chrono>
#include <sys/resource.h>
static void* customAlloc(uint32_t n){ return malloc(n); }
static void chk(Gna2Status s,const char*w){ if(s!=Gna2StatusSuccess){ uint32_t sz=Gna2StatusGetMaxMessageLength(); std::unique_ptr<char[]> m(new char[sz]()); Gna2StatusGetMessage(s,m.get(),sz); fprintf(stderr,"FAIL %s: %s\n",w,m.get()); exit(2);} }
static std::vector<char> rd(const char*p){ FILE*f=fopen(p,"rb"); if(!f){perror(p);exit(1);} fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET); std::vector<char> b(n); fread(b.data(),1,n,f); fclose(f); return b; }
int main(int c,char**v){
  uint32_t H=atoi(v[1]),W=atoi(v[2]),C=atoi(v[3]),F=atoi(v[4]),PH=atoi(v[5]),PW=atoi(v[6]); const uint32_t KH=3,KW=3;
  uint32_t OH=H+2*PH-KH+1, OW=W+2*PW-KW+1;
  auto in=rd(v[7]), wt=rd(v[8]);
  std::vector<int32_t> bias(F,0);
  uint32_t n; chk(Gna2DeviceGetCount(&n),"count"); uint32_t dev=n-1; chk(Gna2DeviceOpen(dev),"open");
  uint32_t sIn=Gna2RoundUpTo64(in.size()), sOut=Gna2RoundUpTo64(OH*OW*F*4), sW=Gna2RoundUpTo64(wt.size()), sB=Gna2RoundUpTo64(F*4);
  uint32_t rw=Gna2RoundUp(sIn+sOut,0x1000), req=rw+sW+sB+4096, got; void*mem; chk(Gna2MemoryAlloc(req,&got,&mem),"alloc");
  uint8_t*p=(uint8_t*)mem; int16_t*pin=(int16_t*)p; memcpy(pin,in.data(),in.size()); p+=sIn; int32_t*pout=(int32_t*)p; memset(pout,0,sOut); p=(uint8_t*)mem+rw;
  int16_t*pw=(int16_t*)p; memcpy(pw,wt.data(),wt.size()); p+=sW; int32_t*pb=(int32_t*)p; memcpy(pb,bias.data(),F*4);
  Gna2Tensor tin=Gna2TensorInit4D(1,H,W,C,Gna2DataTypeInt16,pin), tout=Gna2TensorInit4D(1,OH,OW,F,Gna2DataTypeInt32,pout), tw=Gna2TensorInit4D(F,KH,KW,C,Gna2DataTypeInt16,pw), tb=Gna2TensorInit1D(F,Gna2DataTypeInt32,pb), tact=Gna2TensorInitDisabled();
  Gna2Shape stride=Gna2ShapeInit2D(1,1), pad=Gna2ShapeInit2D(PH,PW);
  Gna2Operation op{}; chk(Gna2OperationInitConvolution(&op,customAlloc,&tin,&tout,&tw,&tb,&tact,&stride,nullptr),"init");
  void**params=(void**)customAlloc(sizeof(void*)*6); for(int i=0;i<6;i++) params[i]=nullptr; params[0]=&stride; params[5]=&pad; op.NumberOfParameters=6; op.Parameters=params;
  Gna2Model model{1,&op}; uint32_t mid; chk(Gna2ModelCreate(dev,&model,&mid),"model");
  uint32_t cfg; chk(Gna2RequestConfigCreate(mid,&cfg),"cfg"); chk(Gna2RequestConfigSetOperandBuffer(cfg,0,0,pin),"in"); chk(Gna2RequestConfigSetOperandBuffer(cfg,0,1,pout),"out");
  chk(Gna2RequestConfigSetAccelerationMode(cfg,Gna2AccelerationModeHardware),"accel");
  double secs=atof(v[9]); long iters=0; struct rusage r0,r1; getrusage(RUSAGE_SELF,&r0); auto t0=std::chrono::steady_clock::now();
  while(true){ uint32_t rid; chk(Gna2RequestEnqueue(cfg,&rid),"enq"); chk(Gna2RequestWait(rid,30000),"wait"); iters++; double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); if(el>=secs) break; }
  getrusage(RUSAGE_SELF,&r1); double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
  double cpu=(r1.ru_utime.tv_sec-r0.ru_utime.tv_sec)+(r1.ru_utime.tv_usec-r0.ru_utime.tv_usec)/1e6+(r1.ru_stime.tv_sec-r0.ru_stime.tv_sec)+(r1.ru_stime.tv_usec-r0.ru_stime.tv_usec)/1e6;
  printf("GNA iters=%ld wall=%.2fs per_iter=%.1fus cpu_time=%.2fs (cpu_util=%.0f%%)\n",iters,wall,wall/iters*1e6,cpu,100*cpu/wall);
  Gna2RequestConfigRelease(cfg); Gna2ModelRelease(mid); Gna2MemoryFree(mem); Gna2DeviceClose(dev); return 0; }
