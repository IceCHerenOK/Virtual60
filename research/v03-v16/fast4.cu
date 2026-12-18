#include <cuda_fp16.h>
__constant__ float q4[8]={0,.14f,.32f,.55f,.85f,1.3f,2.f,3.3f};
template<int B> struct Packed {
 const unsigned char *p; const float *lut;
 __device__ float operator[](int i) const {
   if constexpr(B==32) return ((const float*)p)[i];
   else if constexpr(B==16) return __half2float(((const __half*)p)[i]);
   else {
     int code=(p[i*B/8]>>((i*B)%8))&((1<<B)-1);
     int m=code&((1<<(B-1))-1);
     float z=m/127.f;
     float v=B==8?z*z*8.f:(B==4?lut[m]:(m?1.15f:.2f));
     return code==m?v:-v;
   }
 }
};
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#define OK(call) do{auto e=(call);if(e){puts(cudaGetErrorString(e));exit(1);}}while(0)
template<bool K,int B> __global__ void infer(const unsigned char *x,Packed<B> w,float *out){
 int h=threadIdx.x; __shared__ float lut[8]; if(h<8)lut[h]=q4[h]; __syncthreads(); w.lut=lut;
 x+=9*blockIdx.x;
 __shared__ float hidden[64];
 float z=0;
 if(K){
 #pragma unroll
 for(int j=0;j<30;j++){
 int b=5-j%6;
 int pair=((x[j/6]>>b)&1)*2+((x[4+j/6]>>b)&1);
 z+=w[(4*j+pair)*64+h];
 }
 for(int j=0;j<7;j++)z+=w[(120+64*j+x[j+2])*64+h];
 z+=w[(568+x[8]%8)*64+h];
 hidden[h]=fmaxf(z,0.f)+log1pf(expf(-fabsf(z)));
 }else{
 for(int j=0;j<9;j++)z+=w[(64*j+x[j])*64+h];
 hidden[h]=fmaxf(z,0.f);
 }
 __syncthreads();
 float y=0;
 for(int j=0;j<64;j++)y+=hidden[j]*w[(576+j)*64+h];
 out[64*blockIdx.x+h]=y;
}
template<bool K,int B> void bench(unsigned char*x,unsigned char*w,float*y,int n){
 cudaEvent_t a,b; OK(cudaEventCreate(&a));OK(cudaEventCreate(&b));
 float ms[101];
 for(int j=-10;j<101;j++){
 OK(cudaEventRecord(a));
 infer<K,B><<<n,64>>>(x,Packed<B>{w,nullptr},y);
 OK(cudaEventRecord(b));OK(cudaEventSynchronize(b));
 if(j>=0)OK(cudaEventElapsedTime(ms+j,a,b));
 }
 std::sort(ms,ms+101);
 printf("kron=%d batch=%d median_us=%.3f p95_us=%.3f\n",K,n,ms[50]*1000,ms[95]*1000);
 OK(cudaEventDestroy(a));OK(cudaEventDestroy(b));
}
int main(int argc,char**argv){
 if(argc!=2)return 2;
 int bits=atoi(argv[1]);int bytes=bits*5120;
 const int n=8192;
 unsigned char*x;unsigned char*w;float*y;
 OK(cudaMalloc(&x,9*n)); OK(cudaMalloc(&w,bytes)); OK(cudaMalloc(&y,64*n*4));
 FILE*f=fopen("v4probe.bin","rb");
 auto p=malloc(n*64*4);
 if(!f||fread(p,1,n*9,f)!=n*9)return 3;
 OK(cudaMemcpy(x,p,n*9,cudaMemcpyHostToDevice));
 if(fread(p,1,bytes,f)!=bytes)return 4;
 OK(cudaMemcpy(w,p,bytes,cudaMemcpyHostToDevice));
 for(int batch:{1,n}){
 if(bits==32)bench<true,32>(x,w,y,batch);
if(bits==16)bench<true,16>(x,w,y,batch);
if(bits==8)bench<true,8>(x,w,y,batch);
if(bits==4)bench<true,4>(x,w,y,batch);
if(bits==2)bench<true,2>(x,w,y,batch);
 }
 OK(cudaMemcpy(p,y,n*64*4,cudaMemcpyDeviceToHost));
 FILE*g=fopen("v4probe.out","wb");
 return !g||fwrite(p,4,n*64,g)!=n*64;
}


