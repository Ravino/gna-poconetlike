// gna_conv_act H W C F PH PW in.bin(int16 NHWC) w.bin(int16 F,KH,KW,C) bias.bin(int32 F) m accmin out.bin(int16 NHWC)
// One 3x3 conv with bias and fused leaky-ReLU (slope 0.01) on GNA hardware; output int16 = leaky(acc) * m.
#include "gna2-api.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <memory>
#include <vector>
static void* customAlloc(uint32_t n){ return malloc(n); }
static void chk(Gna2Status s,const char*w){ if(s!=Gna2StatusSuccess){ uint32_t sz=Gna2StatusGetMaxMessageLength(); std::unique_ptr<char[]> m(new char[sz]()); Gna2StatusGetMessage(s,m.get(),sz); fprintf(stderr,"FAIL %s: %s\n",w,m.get()); exit(2);} }
static std::vector<char> rd(const char*p){ FILE*f=fopen(p,"rb"); if(!f){perror(p);exit(1);} fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET); std::vector<char> b(n); if(fread(b.data(),1,n,f)!=(size_t)n) exit(1); fclose(f); return b; }
// slope s (real) -> (code, int16 slope): largest shift code whose slope still fits int16 (best precision)
static void pack(double s,int&code,int16_t&slope){ for(int c=3;c>=0;c--){ double v=s*std::pow(2.0,8*(c+1)); if(v<=32767){ if(v<32){ break; } code=c; slope=(int16_t)std::lround(v); return; } } fprintf(stderr,"slope %g out of range\n",s); exit(3); }
int main(int argc,char**v){
  uint32_t H=atoi(v[1]),W=atoi(v[2]),C=atoi(v[3]),F=atoi(v[4]),PH=atoi(v[5]),PW=atoi(v[6]); double m=atof(v[10]); long accmin=atol(v[11]); const int KNEG=8; const uint32_t KH=getenv("KH")?atoi(getenv("KH")):3, KW=getenv("KW")?atoi(getenv("KW")):3, SH=getenv("SH")?atoi(getenv("SH")):1, SW=getenv("SW")?atoi(getenv("SW")):1; double neg=getenv("NEG")?atof(getenv("NEG")):0.01;
  uint32_t OH=(H+2*PH-KH)/SH+1,OW=(W+2*PW-KW)/SW+1; auto in=rd(v[7]),wt=rd(v[8]),bs=rd(v[9]);
  uint32_t n; chk(Gna2DeviceGetCount(&n),"count"); uint32_t dev=n-1; chk(Gna2DeviceOpen(dev),"open");
  uint32_t sIn=Gna2RoundUpTo64(in.size()), sOut=Gna2RoundUpTo64((size_t)OH*OW*F*2), sW=Gna2RoundUpTo64(wt.size()), sB=Gna2RoundUpTo64(F*4), sP=Gna2RoundUpTo64((KNEG+1)*sizeof(Gna2PwlSegment));
  uint32_t rw=Gna2RoundUp(sIn+sOut,0x1000), req=rw+sW+sB+sP+4096, got; void*mem; chk(Gna2MemoryAlloc(req,&got,&mem),"alloc");
  uint8_t*p=(uint8_t*)mem; int16_t*pin=(int16_t*)p; memcpy(pin,in.data(),in.size()); p+=sIn; int16_t*pout=(int16_t*)p; memset(pout,0,sOut); p=(uint8_t*)mem+rw;
  int16_t*pw=(int16_t*)p; memcpy(pw,wt.data(),wt.size()); p+=sW; int32_t*pb=(int32_t*)p; memcpy(pb,bs.data(),F*4); p+=sB; auto*seg=(Gna2PwlSegment*)p;
  // negative side: KNEG segments between accmin and 0 (each with its own exact yBase) so the slope
  // quantization error is not multiplied by the full distance to the first knee; positive side: one segment.
  int cn,cp; int16_t sn,sp; pack(neg*m,cn,sn); pack(m,cp,sp);
  for(int j=0;j<KNEG;j++){ long b=(long)std::lround((double)accmin*(1.0-(double)j/KNEG)); seg[j].xBase=(int32_t)((b&~3L)|cn); seg[j].Slope=sn; seg[j].yBase=(int16_t)std::lround(std::fmax(-32768.0,(double)(b&~3L)*neg*m)); }
  seg[KNEG].xBase=0|cp; seg[KNEG].Slope=sp; seg[KNEG].yBase=0;
  Gna2Tensor tin=Gna2TensorInit4D(1,H,W,C,Gna2DataTypeInt16,pin), tout=Gna2TensorInit4D(1,OH,OW,F,Gna2DataTypeInt16,pout), tw=Gna2TensorInit4D(F,KH,KW,C,Gna2DataTypeInt16,pw), tb=Gna2TensorInit1D(F,Gna2DataTypeInt32,pb), tact=Gna2TensorInitActivation(KNEG+1,seg);
  Gna2Shape stride=Gna2ShapeInit2D(SH,SW), pad=Gna2ShapeInit2D(PH,PW);
  Gna2Operation op{}; chk(Gna2OperationInitConvolution(&op,customAlloc,&tin,&tout,&tw,&tb,&tact,&stride,nullptr),"init");
  void**params=(void**)customAlloc(sizeof(void*)*6); for(int i=0;i<6;i++) params[i]=nullptr; params[0]=&stride; params[5]=&pad; op.NumberOfParameters=6; op.Parameters=params;
  Gna2Model model{1,&op}; uint32_t mid; chk(Gna2ModelCreate(dev,&model,&mid),"model");
  uint32_t cfg; chk(Gna2RequestConfigCreate(mid,&cfg),"cfg"); chk(Gna2RequestConfigSetOperandBuffer(cfg,0,0,pin),"in"); chk(Gna2RequestConfigSetOperandBuffer(cfg,0,1,pout),"out");
  chk(Gna2RequestConfigSetAccelerationMode(cfg,Gna2AccelerationModeHardware),"accel"); uint32_t rid; chk(Gna2RequestEnqueue(cfg,&rid),"enq"); chk(Gna2RequestWait(rid,30000),"wait");
  if(getenv("ITERS")){ int it=atoi(getenv("ITERS")); auto t0=std::chrono::steady_clock::now(); for(int i=0;i<it;i++){ uint32_t r2; chk(Gna2RequestEnqueue(cfg,&r2),"enq"); chk(Gna2RequestWait(r2,30000),"wait"); } double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/it; fprintf(stderr,"time_us %.1f\n",us); }
  FILE*f=fopen(v[12],"wb"); fwrite(pout,2,(size_t)OH*OW*F,f); fclose(f);
  Gna2RequestConfigRelease(cfg); Gna2ModelRelease(mid); Gna2MemoryFree(mem); Gna2DeviceClose(dev); return 0; }
