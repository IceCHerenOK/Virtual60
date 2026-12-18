#include <cuda_runtime.h>
__global__ void gated(const float*x,const float*anchor,const float*d,const float*g,float*y,float*change){
 int j=threadIdx.x, i=blockIdx.x*64+j;
 float step=(anchor[i]+d[i]-x[i])/(1.f+expf(-g[i]));
 y[i]=x[i]+step;
 float a=step*step,b=x[i]*x[i];
 for(int s=16;s;s/=2){
   a+=__shfl_down_sync(0xffffffff,a,s);
   b+=__shfl_down_sync(0xffffffff,b,s);
 }
 __shared__ float buf[2];
 if(j==32){buf[0]=a;buf[1]=b;}
 __syncthreads();
 if(!j)change[blockIdx.x]=(a+buf[0])/fmaxf(b+buf[1],1e-12f);
}
extern "C" __declspec(dllexport) int gated13(const float*x,const float*anchor,const float*d,const float*g,float*y,float*change,int n,cudaStream_t stream){
 gated<<<n,64,0,stream>>>(x,anchor,d,g,y,change);
 return cudaGetLastError();
}
