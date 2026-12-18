#include <cuda_fp16.h>
template<int B> struct Packed {
 const unsigned char *p;
 unsigned short *index;
 __device__ int mode(int r)const{return (p[8+r/4]>>(2*(r%4)))&3;}
 __device__ int code(int off,int col,int bits)const{
   int bit=col*bits;
   return (p[off+bit/8]>>(bit%8))&((1<<bits)-1);
 }
 __device__ float operator[](int i)const{
   int r=i/64, j=(i%64)/2,m=mode(r);
   int pos=index[r],bits=m?B:B/2;
   int k=code(pos,j,bits);
   auto dict=(const __half*)(p+168);
   float v=__half2float(dict[2*k+i%2]);
   if(m==2){
     int row=(pos-(B==8?15864:7168))/(4*B);
     int d=code((B==8?18936:8704)+16*row,j,4);
     v+=__half2float(dict[2*((1<<B)+d)+i%2]);
   }
   return v;
 }
};
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#define OK(call) do{auto e=(call);if(e){puts(cudaGetErrorString(e));exit(1);}}while(0)
template<bool K,int B> __global__ void infer(const unsigned char *x,Packed<B> w,float *out){
 int h=threadIdx.x;
 __shared__ unsigned short pos[640];
 w.index=pos;
 // Parallel prefix sums of three row counts packed into 10-bit fields.
 __shared__ unsigned counts[64];
 unsigned local=0;
 for(int r=h*10;r<h*10+10;r++)local+=1u<<(10*w.mode(r));
 counts[h]=local;
 __syncthreads();
 for(int d=1;d<64;d*=2){
    unsigned add=h>=d?counts[h-d]:0;
    __syncthreads();
    counts[h]+=add;
    __syncthreads();
 }
 unsigned prior=counts[h]-local;
 for(int r=h*10;r<h*10+10;r++){
    int m=w.mode(r);
    int base=m==0?168+4*((1<<B)+16):(m==1?(B==8?4056:2128):(B==8?15864:7168));
    pos[r]=base+((prior>>(10*m))&1023)*(m?4*B:2*B);
    prior+=1u<<(10*m);
 }
 __syncthreads();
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
 int bits=atoi(argv[1]);if(bits!=8 && bits!=4)return 2;int bytes=bits==8?20472:10240;
 const int n=8192;
 unsigned char*x;unsigned char*w;float*y;
 OK(cudaMalloc(&x,9*n)); OK(cudaMalloc(&w,bytes)); OK(cudaMalloc(&y,64*n*4));
 FILE*f=fopen("pqprobe.bin","rb");
 auto p=malloc(n*64*4);
 if(!f||fread(p,1,n*9,f)!=n*9)return 3;
 OK(cudaMemcpy(x,p,n*9,cudaMemcpyHostToDevice));
 if(fread(p,1,bytes,f)!=bytes)return 4;
 OK(cudaMemcpy(w,p,bytes,cudaMemcpyHostToDevice));
 for(int batch:{1,n}){
if(bits==8)bench<true,8>(x,w,y,batch);
if(bits==4)bench<true,4>(x,w,y,batch);
 }
 OK(cudaMemcpy(p,y,n*64*4,cudaMemcpyDeviceToHost));
 FILE*g=fopen("pqprobe.out","wb");
 return !g||fwrite(p,4,n*64,g)!=n*64;
}

