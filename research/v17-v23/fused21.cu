// Two projections in a single launch. No global buffers other than the result.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
using Byte = unsigned char;
__device__ __forceinline__ float2 load2(const half* p) {
    if (reinterpret_cast<uintptr_t>(p) & 3)
        return make_float2(__half2float(p[0]),__half2float(p[1]));
    return __half22float2(*reinterpret_cast<const half2*>(p));
}
enum Layout { Direct, Factor, Tree };

template<int G, Layout L>
__device__ __forceinline__ int offset(const Byte* codes, int h, int m, int r, int k) {
    constexpr int C = 64 / G;
    const int b = k / G;
    if constexpr (L == Direct)
        return codes[(m*h + r)*C + b] * G + k%G;
    if constexpr (L == Factor)
        return (codes[m*h + r] ^ codes[6*h + m*C + b]) * G + k%G;
    const int low = 6*(h/16);
    return (codes[m*(h/16) + r/16] ^ codes[low + m*16 + r%16]
            ^ codes[low + 96 + m*C + b]) * G + k%G;
}

__device__ __forceinline__ float gelu(float z) {
    return (0.5f*z) * (1.f + erff(z*0.7071067811865475f));
}

// Each block keeps 16 examples resident. Each hidden tile is decoded once
// for the block. The extra column avoids bank conflicts across hidden rows.
template<int G, Layout L>
__global__ void tiled(const float* __restrict__ x, const half* __restrict__ book,
                      const Byte* __restrict__ codes, float* __restrict__ y,
                      int n, int h, int m) {
    __shared__ float input[16][65], up[16][65], down[16][65], act[16][16];
    const int i = threadIdx.x % 16;
    const int j = threadIdx.x / 16;
    const int sample = blockIdx.x * 16 + j;
    float sum[4] = {};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int k = i + p*16;
        input[j][k] = sample < n ? x[size_t(sample)*64 + k] : 0.f;
    }
    for (int base = 0; base < h; base += 16) {
        // Aligned pairs of half values never straddle a codebook entry.
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int k = 2*i + 32*p;
            const int a = offset<G,L>(codes,h,m,base+j,k);
            const int b = offset<G,L>(codes,h,m+1,base+j,k);
            float2 u = load2(book+a);
            float2 v = load2(book+b);
            up[j][k] = u.x; up[j][k+1] = u.y;
            down[j][k] = v.x; down[j][k+1] = v.y;
        }
        __syncthreads();
        float z = 0;
        #pragma unroll 8
        for (int k = 0; k < 64; ++k)
            z = fmaf(input[j][k], up[i][k], z);
        act[j][i] = gelu(z);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float a = act[j][r];
            #pragma unroll
            for (int p = 0; p < 4; ++p)
                sum[p] = fmaf(a,down[r][i + p*16],sum[p]);
        }
        __syncthreads();
    }
    if (sample < n) {
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            y[size_t(sample)*64 + i + p*16] = sum[p];
    }
}

// For small batches each warp handles one hidden row at a time. Only
// a pair of partial output values per lane crosses the warp boundary.
template<int G, Layout L>
__global__ void small(const float* x, const half* book, const Byte* codes,
                      float* y, int h, int m) {
    __shared__ float partial[8][64];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, k = lane*2;
    const size_t idx = size_t(blockIdx.x)*64 + k;
    const float x0 = x[idx], x1 = x[idx+1];
    float s0 = 0, s1 = 0;
    for (int r = warp; r < h; r += 8) {
        const int a = offset<G,L>(codes,h,m,r,k);
        const int b = offset<G,L>(codes,h,m+1,r,k);
        float2 u = load2(book+a);
        float2 v = load2(book+b);
        float z = x0*u.x + x1*u.y;
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            z += __shfl_down_sync(0xffffffff,z,d);
        z = gelu(__shfl_sync(0xffffffff,z,0));
        s0 = fmaf(z,v.x,s0); s1 = fmaf(z,v.y,s1);
    }
    partial[warp][lane] = s0;
    partial[warp][lane+32] = s1;
    __syncthreads();
    if (warp == 0) {
        float a = 0, b = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            a += partial[w][lane]; b += partial[w][lane+32];
        }
        y[idx] = a; y[idx+1] = b;
    }
}

template<int G, Layout L>
void launch(const float* x, const half* book, const Byte* codes, float* y,
            int n, int h, int m, cudaStream_t stream) {
    if (n < 128)
        small<G,L><<<n,256,0,stream>>>(x,book,codes,y,h,m);
    else
        tiled<G,L><<<(n+15)/16,256,0,stream>>>(x,book,codes,y,n,h,m);
}
}

extern "C" __declspec(dllexport) int pair21(
    const float* x, const half* book, const Byte* codes, float* y,
    int n, int h, int g, int layout, int layer, cudaStream_t stream) {
    if (layout < 0 || layout > 2 || layer < 0 || layer > 2) return cudaErrorInvalidValue;
    #define CASE(G) case G: { \
        auto fn = layout == Direct ? launch<G,Direct> : \
                  layout == Factor ? launch<G,Factor> : launch<G,Tree>; \
        fn(x,book,codes,y,n,h,2*layer,stream); break; }
    switch (g) {
        CASE(4) CASE(8) CASE(16) CASE(32) CASE(64)
        default: return cudaErrorInvalidValue;
    }
    #undef CASE
    return cudaGetLastError();
}
