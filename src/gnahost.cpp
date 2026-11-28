// gnahost: tiny C API over the Gna2 API for hybrid CPU/GNA runs (loaded from Python with ctypes).
//   gh_open() -> 0 ok; gh_layer(...) -> layer id >= 0 (builds a conv model once, weights pinned);
//   gh_run(id, in_int16_NHWC, out_int32_NHWC) -> 0 ok; gh_last_us() -> time of the last request (microseconds).
// Layer: int16 input, int16 weights [F][KH][KW][C], zero int32 bias, int32 output (no activation), hardware mode.
#include "gna2-api.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace {
struct Layer { void* mem; int16_t* in; int32_t* out; size_t nin, nout; uint32_t cfg, model; Gna2Operation op; Gna2Tensor tin,tout,tw,tb,tact; Gna2Shape stride,pad; void** params; };
std::vector<Layer*> g_layers; uint32_t g_dev=0; bool g_open=false; double g_last_us=0;
void* alloc_cb(uint32_t n){ return malloc(n); }
}
extern "C" {
int gh_open(){ if(g_open) return 0; uint32_t n=0; if(Gna2DeviceGetCount(&n)!=Gna2StatusSuccess||n==0) return -1; g_dev=n-1; if(Gna2DeviceOpen(g_dev)!=Gna2StatusSuccess) return -2; g_open=true; return 0; }
int gh_layer(int H,int W,int C,int F,int KH,int KW,int SH,int SW,int PH,int PW,const int16_t* w){
  auto* L=new Layer(); int OH=(H+2*PH-KH)/SH+1, OW=(W+2*PW-KW)/SW+1;
  L->nin=(size_t)H*W*C; L->nout=(size_t)OH*OW*F; size_t nw=(size_t)F*KH*KW*C;
  uint32_t sIn=Gna2RoundUpTo64(L->nin*2), sOut=Gna2RoundUpTo64(L->nout*4), sW=Gna2RoundUpTo64(nw*2), sB=Gna2RoundUpTo64(F*4);
  uint32_t rw=Gna2RoundUp(sIn+sOut,0x1000), req=rw+sW+sB+4096, got;
  if(Gna2MemoryAlloc(req,&got,&L->mem)!=Gna2StatusSuccess) return -3;
  uint8_t* p=(uint8_t*)L->mem; L->in=(int16_t*)p; p+=sIn; L->out=(int32_t*)p; memset(L->out,0,sOut); p=(uint8_t*)L->mem+rw;
  int16_t* pw=(int16_t*)p; memcpy(pw,w,nw*2); p+=sW; int32_t* pb=(int32_t*)p; memset(pb,0,F*4);
  L->tin=Gna2TensorInit4D(1,H,W,C,Gna2DataTypeInt16,L->in); L->tout=Gna2TensorInit4D(1,OH,OW,F,Gna2DataTypeInt32,L->out);
  L->tw=Gna2TensorInit4D(F,KH,KW,C,Gna2DataTypeInt16,pw); L->tb=Gna2TensorInit1D(F,Gna2DataTypeInt32,pb); L->tact=Gna2TensorInitDisabled();
  L->stride=Gna2ShapeInit2D(SH,SW); L->pad=Gna2ShapeInit2D(PH,PW); L->op={};
  if(Gna2OperationInitConvolution(&L->op,alloc_cb,&L->tin,&L->tout,&L->tw,&L->tb,&L->tact,&L->stride,nullptr)!=Gna2StatusSuccess) return -4;
  L->params=(void**)malloc(sizeof(void*)*6); for(int i=0;i<6;i++) L->params[i]=nullptr; L->params[0]=&L->stride; L->params[5]=&L->pad; L->op.NumberOfParameters=6; L->op.Parameters=L->params;
  Gna2Model model{1,&L->op}; if(Gna2ModelCreate(g_dev,&model,&L->model)!=Gna2StatusSuccess) return -5;
  if(Gna2RequestConfigCreate(L->model,&L->cfg)!=Gna2StatusSuccess) return -6;
  Gna2RequestConfigSetOperandBuffer(L->cfg,0,0,L->in); Gna2RequestConfigSetOperandBuffer(L->cfg,0,1,L->out);
  if(Gna2RequestConfigSetAccelerationMode(L->cfg,Gna2AccelerationModeHardware)!=Gna2StatusSuccess) return -7;
  g_layers.push_back(L); return (int)g_layers.size()-1; }
int gh_run(int id,const int16_t* in,int32_t* out){
  Layer* L=g_layers[id]; memcpy(L->in,in,L->nin*2); auto t0=std::chrono::steady_clock::now();
  uint32_t rid; if(Gna2RequestEnqueue(L->cfg,&rid)!=Gna2StatusSuccess) return -1; if(Gna2RequestWait(rid,30000)!=Gna2StatusSuccess) return -2;
  g_last_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count(); memcpy(out,L->out,L->nout*4); return 0; }
double gh_last_us(){ return g_last_us; }
long gh_out_elems(int id){ return (long)g_layers[id]->nout; }
}
