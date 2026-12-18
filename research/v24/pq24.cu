// Product-quantized embedding and head. No dense vocabulary table.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

namespace {
using Byte = unsigned char;
using Id = int64_t;
constexpr int block = 256;

template<int G, int W>
__global__ void fetch(const Id* ids, const Byte* codes, const half* book,
                      half* out, int v) {
    const Id id = ids[blockIdx.x];
    const int k = threadIdx.x;
    const int g = k/W;
    const size_t dst = size_t(blockIdx.x)*(G*W)+k;
    if (id < 0 || id >= v) {
        out[dst] = __float2half(CUDART_NAN_F);
        return;
    }
    const int code = codes[id*G+g];
    out[dst] = book[(g*256+code)*W + k%W];
}

// Each block computes the 256 possible group dot products for one input.
// FP16 products are exactly representable in FP32.
template<int G, int W>
__global__ void build_lut(const half* x, const half* book, float* table) {
    const int group = blockIdx.x%G;
    const int entry = group*256+threadIdx.x;
    x += size_t(blockIdx.x)*W;
    book += entry*W;
    float sum = 0.f;
    #pragma unroll
    for (int j=0; j<W; ++j)
        sum = fmaf(__half2float(x[j]),__half2float(book[j]),sum);
    table[size_t(blockIdx.x)*256+threadIdx.x] = sum;
}

// Table accesses dominate this phase. Keep rows from one input adjacent
// in the launch grid, so their small LUTs can be reused by the same SM.
template<bool Aligned>
__global__ void sum80(const Byte* __restrict__ codes, const float* __restrict__ table,
                      const float* __restrict__ bias, float* __restrict__ out,
                      int v, int blocks_per_row) {
    const int n = blockIdx.x/blocks_per_row;
    const int row = (blockIdx.x%blocks_per_row)*(block/4) + threadIdx.x/4;
    const unsigned active = __ballot_sync(0xffffffffu,row<v);
    if (row >= v) return;
    const int lane = threadIdx.x%4;
    codes += row*80 + lane*4;
    table += size_t(n)*80*256 + lane*4*256;
    // Four threads read 16 contiguous bytes at a time for one vocabulary row.
    float a=0, b=0, c=0, d=0;
    #pragma unroll
    for (int j=0; j<80; j+=16) {
        uchar4 q;
        if constexpr (Aligned)
            q = *reinterpret_cast<const uchar4*>(codes+j);
        else
            q = make_uchar4(codes[j],codes[j+1],codes[j+2],codes[j+3]);
        a += table[(j+0)*256 + q.x];
        b += table[(j+1)*256 + q.y];
        c += table[(j+2)*256 + q.z];
        d += table[(j+3)*256 + q.w];
    }
    float total = (a+b)+(c+d);
    // The final warp may be partial, but every four-lane group is complete.
    total += __shfl_down_sync(active,total,2,4);
    total += __shfl_down_sync(active,total,1,4);
    if (!lane) out[size_t(n)*v+row] = total+bias[row];
}

template<bool Aligned>
__global__ void sum6(const Byte* __restrict__ codes, const float* __restrict__ table,
                     const float* __restrict__ bias, float* __restrict__ out,
                     int v, int blocks_per_row) {
    const int n = blockIdx.x/blocks_per_row;
    const int row = (blockIdx.x%blocks_per_row)*block + threadIdx.x;
    if (row >= v) return;
    codes += row*6;
    table += size_t(n)*6*256;
    float a=0, b=0;
    #pragma unroll
    for (int j=0; j<6; j+=2) {
        uchar2 q;
        if constexpr (Aligned)
            q = *reinterpret_cast<const uchar2*>(codes+j);
        else
            q = make_uchar2(codes[j],codes[j+1]);
        a += table[j*256+q.x];
        b += table[(j+1)*256+q.y];
    }
    out[size_t(n)*v+row] = (a+b)+bias[row];
}
}

extern "C" __declspec(dllexport) int lookup24(
    const Id* ids, const Byte* codes, const half* book, half* out,
    int n, int v, int g, cudaStream_t stream) {
    if (g == 80)
        fetch<80,4><<<n,320,0,stream>>>(ids,codes,book,out,v);
    else if (g == 6)
        fetch<6,16><<<n,96,0,stream>>>(ids,codes,book,out,v);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

extern "C" __declspec(dllexport) int project24(
    const half* x, const Byte* codes, const half* book, const float* bias,
    float* table, float* out, int n, int v, int g, cudaStream_t stream) {
    if (g == 80)
        build_lut<80,4><<<n*g,256,0,stream>>>(x,book,table);
    else if (g == 6)
        build_lut<6,16><<<n*g,256,0,stream>>>(x,book,table);
    else return cudaErrorInvalidValue;
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (g == 80) {
        const int blocks = (v+block/4-1)/(block/4);
        if (reinterpret_cast<uintptr_t>(codes)%4 == 0)
            sum80<true><<<n*blocks,block,0,stream>>>(codes,table,bias,out,v,blocks);
        else
            sum80<false><<<n*blocks,block,0,stream>>>(codes,table,bias,out,v,blocks);
    } else {
        const int blocks = (v+block-1)/block;
        if (reinterpret_cast<uintptr_t>(codes)%2 == 0)
            sum6<true><<<n*blocks,block,0,stream>>>(codes,table,bias,out,v,blocks);
        else
            sum6<false><<<n*blocks,block,0,stream>>>(codes,table,bias,out,v,blocks);
    }
    return cudaGetLastError();
}
