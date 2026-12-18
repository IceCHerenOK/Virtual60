#include <cuda_runtime.h>
__constant__ float gain6[16]={0.05010986328125,0.07135009765625,0.1015625,0.14453125,0.2056884765625,0.29296875,0.416748046875,0.59326171875,0.8447265625,1.2021484375,1.7109375,2.435546875,3.466796875,4.93359375,7.0234375,10.0};
template<int B> struct Packed {
 const unsigned char*p;
 unsigned *index;
 __device__ int mode(int r)const{return (p[72+r/2]>>(4*(r%2)))&15;}
 __device__ float operator[](int i)const{
   int r=i/64,h=i%64,b=mode(r),d=(1<<b)-1;
   unsigned offsets=index[r];
   int s=(offsets&65535)+h/(2*B);
   int scale=(p[s]>>(4*((h/B)%2)))&15;
   int bit=h*b,off=(offsets>>16)+bit/8;
   unsigned v=p[off];
   if(bit%8+b>8)v|=unsigned(p[off+1])<<8;
   return (int((v>>(bit%8))&d)-d*.5f)*(2*gain6[scale]/d);
 }
};
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#define OK(call) do{auto e=(call);if(e){puts(cudaGetErrorString(e));exit(1);}}while(0)
template<bool K,int B> __global__ void infer(const unsigned char *x,Packed<B> w,float *out){

 int h=threadIdx.x;
 __shared__ unsigned pos[640];
 __shared__ unsigned long long counts[64];
 w.index=pos;
 unsigned long long local=0;
 for(int r=h*10;r<h*10+10;r++)local+=1ull<<(10*(w.mode(r)-2));
 counts[h]=local;
 __syncthreads();
 for(int d=1;d<64;d*=2){
    auto add=h>=d?counts[h-d]:0ull;
    __syncthreads();
    counts[h]+=add;
    __syncthreads();
 }
 auto prior=counts[h]-local;
 int start[5],values[5],base=392;
 for(int k=0;k<5;k++){
    int n=(counts[63]>>(10*k))&1023;
    start[k]=base;
    values[k]=base+n*32/B;
    base=values[k]+n*(k+2)*8;
 }
 for(int r=h*10;r<h*10+10;r++){
    int k=w.mode(r)-2,rank=(prior>>(10*k))&1023;
    pos[r]=(start[k]+rank*32/B)|((values[k]+rank*(k+2)*8)<<16);
    prior+=1ull<<(10*k);
 }
 __syncthreads();
 int dest=w.p[8+h];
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
 hidden[dest]=fmaxf(z,0.f)+log1pf(expf(-fabsf(z)));
 }else{
 for(int j=0;j<9;j++)z+=w[(64*j+x[j])*64+h];
 hidden[dest]=fmaxf(z,0.f);
 }
 __syncthreads();
 float y=0;
 for(int j=0;j<64;j++)y+=hidden[j]*w[(576+j)*64+h];
 out[64*blockIdx.x+dest]=y;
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
 int bits=atoi(argv[1]);if(bits!=8 && bits!=4 && bits!=16)return 2;int bytes=20480;
 const int n=8192;
 unsigned char*x;unsigned char*w;float*y;
 OK(cudaMalloc(&x,9*n)); OK(cudaMalloc(&w,bytes)); OK(cudaMalloc(&y,64*n*4));
 FILE*f=fopen("gsprobe.bin","rb");
 auto p=malloc(n*64*4);
 if(!f||fread(p,1,n*9,f)!=n*9)return 3;
 OK(cudaMemcpy(x,p,n*9,cudaMemcpyHostToDevice));
 if(fread(p,1,bytes,f)!=bytes)return 4;
 OK(cudaMemcpy(w,p,bytes,cudaMemcpyHostToDevice));
 for(int batch:{1,n}){
if(bits==8)bench<true,8>(x,w,y,batch);
if(bits==16)bench<true,16>(x,w,y,batch);if(bits==4)bench<true,4>(x,w,y,batch);
 }
 OK(cudaMemcpy(p,y,n*64*4,cudaMemcpyDeviceToHost));
 FILE*g=fopen("gsprobe.out","wb");
 return !g||fwrite(p,4,n*64,g)!=n*64;
}


