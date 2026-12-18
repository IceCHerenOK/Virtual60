// One device allocation for a stored model. Unpack individual values in registers.
#include <cuda_fp16.h>
#include "native23.cu"

namespace {
template<int Format>
struct Packed {
    const unsigned char* data;
    int start;
    __device__ __forceinline__ Packed operator+(int shift) const {
        return {data,start+shift};
    }
    __device__ __forceinline__ float operator[](int local) const {
        const int i=start+local;
        const auto halfs=reinterpret_cast<const __half*>(data);
        if constexpr (Format==0) {
            return __half2float(halfs[i]);
        } else if constexpr (Format==3) {
            if (i>=2560) return __half2float(halfs[1184+(i-2560)]);
            const int code=data[2048+i/8];
            // Corrupt code indices never access memory beyond the dictionary.
            if (code>=128) return CUDART_NAN_F;
            return __half2float(halfs[8*code+(i&7)])+float(((i>>3)&7)==(i&7));
        } else {
            const float scale=__half2float(halfs[i/32]);
            const auto code=data+2546;
            if constexpr(Format==1) {
                return scale*float(reinterpret_cast<const signed char*>(code)[i]);
            } else {
                return scale*float(((code[i/2]>>((i&1)*4))&15)-8);
            }
        }
    }
};
}

#ifndef VIRTUAL60_SINGLE_MODEL
extern "C" __declspec(dllexport) int packed23(
    const unsigned char* x,const unsigned char* bytes,float* y,int n,int fmt,cudaStream_t stream) {
    if(n<=0 || reinterpret_cast<uintptr_t>(bytes)%2!=0) return cudaErrorInvalidValue;
    switch(fmt){
        case 0:evaluate<80,10><<<n,1024,0,stream>>>(x,Packed<0>{bytes,0},y);break;
        case 1:evaluate<80,10><<<n,1024,0,stream>>>(x,Packed<1>{bytes,0},y);break;
        case 2:evaluate<80,10><<<n,1024,0,stream>>>(x,Packed<2>{bytes,0},y);break;
        case 3:evaluate<80,10><<<n,1024,0,stream>>>(x,Packed<3>{bytes,0},y);break;
        default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
#endif
