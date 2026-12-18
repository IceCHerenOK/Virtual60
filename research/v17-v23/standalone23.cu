// Self-contained Windows V23 demo. Only the NVIDIA driver is required to run it.
#define VIRTUAL60_SINGLE_MODEL
#ifdef VIRTUAL60_HALF
#include "packed23.cu"
#include "v23/native/half23.inc"
static_assert(sizeof(bytes23)==40736*2);
#else
#include "native23.cu"
#include "v23/native/packed23.inc"
static_assert(sizeof(bytes23)==40736*4);
#endif
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdlib>
#include <cmath>
#include <algorithm>
static_assert(sizeof(alphabet23)==65);

void check23(cudaError_t code) {
    if (code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

__global__ void select23(const float* scores, unsigned char* dst, unsigned seed,
                         int pos, float temperature, float* first) {
    // One small CDF per token. Keep the newly generated IDs on the device.
    float best=-CUDART_INF_F;
    int top=0;
    for (int j=0;j<64;j++) {
        if (pos==0) first[j]=scores[j];
        if (!isfinite(scores[j])) { *dst=255; return; }
        if (scores[j]>best) { best=scores[j]; top=j; }
    }
    if (temperature==0) { *dst=(unsigned char)top; return; }
    unsigned x=seed+0x9e3779b9u*unsigned(pos+1);
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    x^=x>>16;
    double sum=0;
    double cdf[64];
    for(int j=0;j<64;j++){
        sum+=exp((double(scores[j])-double(best))/double(temperature));
        cdf[j]=sum;
    }
    const double cutoff=(double(x)+0.5)*(1./4294967296.)*sum;
    int k=0;
    while(k<63 && cdf[k]<=cutoff) ++k;
    *dst=(unsigned char)k;
}

std::string escaped23(const std::string& text) {
    std::string out;
    for (char c : text) {
        if (c==10) out+="\\n";
        else if(c==34 || c==92) {out+=char(92);out+=c;}
        else out+=c;
    }
    return out;
}
double argument23(const std::string& s,double maxval,bool whole) {
    size_t read=0;
    const double val=std::stod(s,&read);
    if (read!=s.size() || !std::isfinite(val) || val<0 || val>maxval || (whole && val!=std::floor(val)))
        throw std::invalid_argument("invalid numeric argument");
    return val;
}
int main(int argc,char** argv) try {
    bool json=false;
    int count=160;
    unsigned seed=23;
    float temp=.85f;
    std::string text="To be, or";
    for (int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if (arg=="--json") {json=true; continue;}
        if (arg=="--help") {
            std::cout<<"Virtual60.exe [--context \"To be, or\"] [--count 160] [--seed 23] [--temperature 0.85] [--json]\n";
            return 0;
        }
        if (++i==argc) throw std::invalid_argument("missing value");
        if (arg=="--context") text=argv[i];
        else if (arg=="--count") count=int(argument23(argv[i],4096,true));
        else if (arg=="--seed") seed=unsigned(argument23(argv[i],4294967295.,true));
        else if (arg=="--temperature") temp=float(argument23(argv[i],5,false));
        else throw std::invalid_argument("unknown option");
    }
    const std::string chars(alphabet23);
    if (text.size()!=9 || text.find_first_not_of(chars)!=std::string::npos)
        throw std::invalid_argument("use exactly nine supported English characters");
    if(count==0) throw std::invalid_argument("count must be 1..4096");
    std::vector<unsigned char> ids(count+9);
    for (size_t j=0;j<9;++j) ids[j]=(unsigned char)chars.find(text[j]);
    cudaDeviceProp device{};
    check23(cudaGetDeviceProperties(&device,0));
    check23(cudaSetDevice(0));
    float *weights=nullptr,*logits=nullptr;
    unsigned char *tokens=nullptr;
    check23(cudaMalloc(&weights,sizeof(bytes23)));
    check23(cudaMalloc(&tokens,ids.size()));
    check23(cudaMalloc(&logits,128*sizeof(float)));
    check23(cudaMemcpy(weights,bytes23,sizeof(bytes23),cudaMemcpyHostToDevice));
    check23(cudaMemcpy(tokens,ids.data(),9,cudaMemcpyHostToDevice));
    auto one=[&](int i) {
#ifdef VIRTUAL60_HALF
        evaluate<80,10><<<1,1024>>>(tokens+i,Packed<0>{reinterpret_cast<const unsigned char*>(weights),0},logits);
#else
        evaluate<80,10><<<1,1024>>>(tokens+i,static_cast<const float*>(weights),logits);
#endif
        check23(cudaGetLastError());
        select23<<<1,1>>>(logits,tokens+9+i,seed,i,temp,logits+64);
        check23(cudaGetLastError());
    };
    for (int j=0;j<8;j++) one(0);
    cudaEvent_t start,stop;
    check23(cudaEventCreate(&start));check23(cudaEventCreate(&stop));
    check23(cudaEventRecord(start));
    for (int j=0;j<count;j++) one(j);
    check23(cudaEventRecord(stop));
    check23(cudaEventSynchronize(stop));
    float ms=0,first[64];
    check23(cudaEventElapsedTime(&ms,start,stop));
    check23(cudaMemcpy(ids.data(),tokens,ids.size(),cudaMemcpyDeviceToHost));
    check23(cudaMemcpy(first,logits+64,sizeof(first),cudaMemcpyDeviceToHost));
    check23(cudaEventDestroy(stop));check23(cudaEventDestroy(start));
    check23(cudaFree(logits));check23(cudaFree(tokens));check23(cudaFree(weights));
    std::string result;
    for(auto id:ids) {
        if(id>=64)throw std::runtime_error("nonfinite prediction");
        result+=chars[id];
    }
    if (!json) {
        std::cout<<"Virtual60 V23 | "<<device.name<<" | "<<sizeof(bytes23)<<" bytes | 2^60 structured weights\n\n"
            <<result<<"\n\n"<<count<<" characters, "<<std::fixed<<std::setprecision(3)<<ms<<" ms (GPU)\n";
        return 0;
    }
    std::cout<<std::setprecision(10)<<"{\"device\":\""<<escaped23(device.name)<<"\",\"sha\":\""<<sha23
        <<"\",\"weight_bytes\":"<<sizeof(bytes23)<<",\"buffer_bytes\":"<<sizeof(bytes23)+ids.size()+128*sizeof(float)
        <<",\"count\":"<<count<<",\"gpu_ms\":"<<ms<<",\"text\":\""<<escaped23(result)<<"\",\"logits\":[";
    for (int j=0;j<64;j++)std::cout<<(j?",":"")<<first[j];
    std::cout<<"]}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"Virtual60 V23 - "<<e.what()<<"\n";
    return 1;
}
