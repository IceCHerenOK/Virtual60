#include <cuda_runtime.h>
#include <cuda_fp16.h>
// One warp solves a 128-column block. Each lane holds four coordinates.
__global__ void feedback(float* x,const float* u,const half* meta,unsigned char* codes,float* errors,int k,int start){
    int lane=threadIdx.x&31,r=blockIdx.x*4+threadIdx.x/32;
    int idx=r*k+start;
    float a=__half2float(meta[2*r]),s=__half2float(meta[2*r+1]);
    float z[4];
    #pragma unroll
    for(int i=0;i<4;i++) z[i]=x[idx+32*i+lane];
    for(int i=0;i<128;i++){
        float err=0;
        if(lane==(i&31)){
            float v=z[i>>5];
            int c=max(0,min(7,__float2int_rn((v-a)/s)));
            codes[r*128+i]=c;
            float q=__half2float(__float2half_rn(a+s*c));
            err=(v-q)/u[(start+i)*k+start+i];
            errors[r*128+i]=err;
        }
        err=__shfl_sync(0xffffffff,err,i&31);
        #pragma unroll
        for(int j=0;j<4;j++) if(j*32+lane>i) z[j]-=err*u[(start+i)*k+start+j*32+lane];
    }
}
extern "C" __declspec(dllexport) int solve9(float*x,float*u,half*meta,unsigned char*c,float*e,int n,int k,int start,cudaStream_t stream){
    feedback<<<n/4,128,0,stream>>>(x,u,meta,c,e,k,start);
    return cudaGetLastError();
}

