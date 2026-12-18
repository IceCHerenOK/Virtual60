// Packed scalar controls. One block per input vector. Each warp processes
// strided hidden rows, keeping two output coordinates per lane in registers.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
using Byte = unsigned char;

// The bit widths divide four, so both adjacent codes fit into one byte.
// Packing starts at the least significant bits of each byte.
template<int Bits>
__device__ __forceinline__ float2 weights(const Byte* codes, const half* scales,
                                          int row, int lane) {
    constexpr int mask = (1 << Bits) - 1;
    const int bit = 2*lane*Bits;
    const unsigned pair = codes[row*(8*Bits) + bit/8] >> (bit%8);
    const int even = pair & mask;
    const int odd = (pair >> Bits) & mask;
    const float s = __half2float(scales[row]);
    return make_float2((2*even-mask)*s, (2*odd-mask)*s);
}

template<int Bits, int Warps>
__global__ void scalar(const float* __restrict__ x, const half* __restrict__ scales,
                       const Byte* __restrict__ codes, float* __restrict__ out,
                       int hidden, int first) {
    __shared__ float partial[Warps][64];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const size_t idx = size_t(blockIdx.x)*64 + 2*lane;
    const float x0 = x[idx], x1 = x[idx+1];
    float sum0 = 0, sum1 = 0;
    for (int r = warp; r < hidden; r += Warps) {
        const float2 a = weights<Bits>(codes,scales,first+r,lane);
        const float2 b = weights<Bits>(codes,scales,first+r+hidden,lane);
        float z = x0*a.x + x1*a.y;
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            z += __shfl_down_sync(0xffffffff,z,d);
        z = __shfl_sync(0xffffffff,z,0);
        const float act = (0.5f*z)*(1.f+erff(z*0.7071067811865475f));
        sum0 = fmaf(act,b.x,sum0);
        sum1 = fmaf(act,b.y,sum1);
    }
    partial[warp][lane] = sum0;
    partial[warp][lane+32] = sum1;
    __syncthreads();
    if (warp == 0) {
        float a = 0, b = 0;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) {
            a += partial[w][lane];
            b += partial[w][lane+32];
        }
        out[idx] = a;
        out[idx+1] = b;
    }
}

template<int Bits>
void launch(const float* x, const half* scales, const Byte* codes, float* out,
            int n, int hidden, int first, cudaStream_t stream) {
    if (n <= 8 && hidden >= 16)
        scalar<Bits,16><<<n,512,0,stream>>>(x,scales,codes,out,hidden,first);
    else
        scalar<Bits,8><<<n,256,0,stream>>>(x,scales,codes,out,hidden,first);
}
}

extern "C" __declspec(dllexport) int scalar21(
    const float* x, const half* scales, const Byte* codes, float* out,
    int n, int hidden, int bits, int layer, cudaStream_t stream) {
    if (n < 1 || hidden < 1 || hidden > 4096 || layer < 0 || layer > 2 ||
        (bits != 1 && bits != 2 && bits != 4)) return cudaErrorInvalidValue;
    auto fn = bits == 1 ? launch<1> : bits == 2 ? launch<2> : launch<4>;
    fn(x,scales,codes,out,n,hidden,2*layer*hidden,stream);
    return cudaGetLastError();
}
