#include <cuda_fp16.h>
#include <cuda_runtime.h>
using byte=unsigned char;
template<int G,int B>
__device__ float value(const byte* row,int j){
    const byte* a=row+(j/G)*(4+G*B/8);
    const half* meta=reinterpret_cast<const half*>(a);
    int bit=(j%G)*B;
    int k=4+bit/8;
    unsigned u=a[k];
    if constexpr(B==3)if((bit&7)>5)u|=unsigned(a[k+1])<<8;
    unsigned v=(u>>(bit&7))&((1<<B)-1);
    return __half2float(__float2half_rn(__half2float(meta[0])+v*__half2float(meta[1])));
}
template<int G,int B,int T>
__global__ void dot(const byte* data,const half* x,half* y,int m,int n,int k,int stride){
    int lane=threadIdx.x&31;
    int r=blockIdx.x*4+threadIdx.x/32;
    if(r>=n)return;
    const byte* w=data+r*(k/G)*(4+G*B/8);
    float acc[T]={};
    for(int j=lane;j<k;j+=32){
        float v=value<G,B>(w,j);
        #pragma unroll
        for(int i=0;i<T;i++){
            int t=blockIdx.y*T+i;
            if(t<m)acc[i]+=v*__half2float(x[t*k+j]);
        }
    }
    #pragma unroll
    for(int i=0;i<T;i++){
        for(int d=16;d;d/=2)acc[i]+=__shfl_down_sync(0xffffffff,acc[i],d);
        int t=blockIdx.y*T+i;
        if(!lane&&t<m)y[t*stride+r]=__float2half(acc[i]);
    }
}
__global__ void gather(const byte* w,const long long* ids,half* y,int split){
    int r=ids[blockIdx.x];
    for(int j=threadIdx.x;j<896;j+=blockDim.x){
        float a=r<split?value<128,4>(w+r*476,j):value<128,3>(w+split*476+(r-split)*364,j);
        y[blockIdx.x*896+j]=__float2half(a);
    }
}
template<int G,int B>
void launch(const byte*w,const half*x,half*y,int m,int n,int k,int stride,cudaStream_t stream){
    if(m==1)dot<G,B,1><<<(n+3)/4,128,0,stream>>>(w,x,y,m,n,k,stride);
    else dot<G,B,8><<<dim3((n+3)/4,(m+7)/8),128,0,stream>>>(w,x,y,m,n,k,stride);
}
extern "C" __declspec(dllexport) int project(const byte*w,const half*x,half*y,int m,int n,int k,int stride,int g,int b,cudaStream_t stream){
    if(b==3)launch<128,3>(w,x,y,m,n,k,stride,stream);
    else if(g==64)launch<64,4>(w,x,y,m,n,k,stride,stream);
    else launch<128,4>(w,x,y,m,n,k,stride,stream);
    return cudaGetLastError();
}
extern "C" __declspec(dllexport) int lookup8(const byte*w,const long long*ids,half*y,int m,int split,cudaStream_t stream){
    gather<<<m,256,0,stream>>>(w,ids,y,split);
    return cudaGetLastError();
}
