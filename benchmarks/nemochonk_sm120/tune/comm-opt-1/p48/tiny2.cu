#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;
template<int NT,int R,int K,bool ROUTER>
__global__ void tiny(const bf* __restrict__ x,const void* __restrict__ w,void* __restrict__ out,int n) {
  int t=threadIdx.x,row=blockIdx.x,i=blockIdx.y*R;
  float v[R]={};
  constexpr int V=ROUTER?4:8;
  #pragma unroll 2
  for (int h=t*V;h<K;h+=NT*V) {
    float f[V];
    int4 p=static_cast<const int4*>(w)[(row*K+h)/V];
    #pragma unroll
    for(int j=0;j<V;++j) {
      if constexpr(ROUTER) f[j]=reinterpret_cast<float*>(&p)[j];
      else f[j]=__bfloat162float(reinterpret_cast<bf*>(&p)[j]);
    }
    #pragma unroll
    for(int r=0;r<R;++r) {
      using vec=typename std::conditional<ROUTER,int2,int4>::type;
      vec a=*reinterpret_cast<const vec*>(x+(i+r)*K+h);
      #pragma unroll
      for(int j=0;j<V;++j) v[r]=fmaf(f[j],__bfloat162float(reinterpret_cast<bf*>(&a)[j]),v[r]);
    }
  }
  __shared__ float sh[R][NT/32];
  #pragma unroll
  for(int r=0;r<R;r++) {
    #pragma unroll
    for(int j=16;j;j/=2)v[r]+=__shfl_down_sync(0xffffffff,v[r],j);
    if(!(t%32))sh[r][t/32]=v[r];
  }
  __syncthreads();
  if(t<32*R){
    int r=t/32, lane=t%32;
    float a=lane<NT/32?sh[r][lane]:0;
    #pragma unroll
    for(int j=NT/64;j;j/=2)a+=__shfl_down_sync(0xffffffff,a,j);
    if(!lane){
      if constexpr(ROUTER)static_cast<float*>(out)[(i+r)*n+row]=a;
      else static_cast<bf*>(out)[(i+r)*n+row]=__float2bfloat16(a);
    }
  }
}
template<int NT,int R> void launch(const bf* x,const void* w,void* y,int m,int n,int k,int router,cudaStream_t s){
 dim3 grid(n,m/R);
 if(router)tiny<NT,R,5632,true><<<grid,NT,0,s>>>(x,w,y,n);
 else if(k==5632)tiny<NT,R,5632,false><<<grid,NT,0,s>>>(x,w,y,n);
 else if(k==1536)tiny<NT,R,1536,false><<<grid,NT,0,s>>>(x,w,y,n);
 else if(k==1792)tiny<NT,R,1792,false><<<grid,NT,0,s>>>(x,w,y,n);
}
extern "C" int compute(const bf* x,const void* w,void* y,int m,int n,int k,int router,cudaStream_t s,int nt,int r){
 if((router && k!=5632)||(k!=5632&&k!=1536&&k!=1792)||r<=0||m%r||!x||!w||!y)return -1;
 #define TRY(N,R) if(nt==N&&r==R){launch<N,R>(x,w,y,m,n,k,router,s);return (int)cudaGetLastError();}
 TRY(128,4) TRY(256,4) TRY(128,2) TRY(256,2) TRY(256,1) TRY(512,1) TRY(128,1) TRY(512,4) TRY(256,5) TRY(256,6) TRY(512,5) TRY(512,6)
 return -2;
}
