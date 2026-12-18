// One warp per TT example, one block per other example.
// A malformed byte poisons only that example, with no out-of-range lookup.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
using Byte = unsigned char;
constexpr unsigned mask = 0xffffffffu;

__device__ __forceinline__ bool invalid(const Byte* row) {
    unsigned bits = 0;
    #pragma unroll
    for (int j = 0; j < 9; ++j) bits |= row[j];
    return bits >= 64;
}

// The low lanes hold the previous state. Stripe its rows across groups
// of lanes, then reduce partial sums for each destination column.
template<int R, int S>
__device__ __forceinline__ float advance(float v, const float* core, int lane) {
    constexpr int width = S <= 8 ? 8 : 16;
    constexpr int groups = 32/width;
    const int col = lane % width;
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < R; j += groups) {
        const int row = j + lane/width;
        const float val = __shfl_sync(mask,v,row);
        const float w = col < S ? core[row*S+col] : 0.f;
        sum = fmaf(val,w,sum);
    }
    #pragma unroll
    for (int d = 16; d >= width; d >>= 1)
        sum += __shfl_down_sync(mask,sum,d);
    return sum;
}

__global__ void chain(const Byte* x, const float* p, float* out, int n) {
    const int sample = blockIdx.x * 4 + threadIdx.x/32;
    if (sample >= n) return;
    const int lane = threadIdx.x % 32;
    x += size_t(sample)*9;
    out += size_t(sample)*64;
    if (invalid(x)) {
        out[lane] = out[lane+32] = CUDART_NAN_F;
        return;
    }
    float v = lane < 8 ? p[x[0]*8+lane] : 0.f;
    p += 64*8;
    #pragma unroll
    for (int i = 1; i <= 5; ++i) {
        v = advance<8,8>(v,p + x[i]*64,lane);
        p += 64*64;
    }
    v = advance<8,10>(v,p+x[6]*80,lane);
    p += 64*80;
    v = advance<10,10>(v,p+x[7]*100,lane);
    p += 64*100;
    v = advance<10,12>(v,p+x[8]*120,lane);
    p += 64*120;
    // Groups of four lanes split the 12 coordinates into three stripes of four.
    // Each group reads four adjacent weights per stripe.
    #pragma unroll
    for (int i = 0; i < 64; i += 8) {
        const int symbol = i + lane/4;
        float z = 0;
        #pragma unroll
        for (int j = 0; j < 12; j += 4) {
            const int k = j + lane%4;
            z = fmaf(__shfl_sync(mask,v,k),p[symbol*12+k],z);
        }
        z += __shfl_down_sync(mask,z,2);
        z += __shfl_down_sync(mask,z,1);
        if (lane%4 == 0) out[symbol] = z;
    }
}

// One half warp computes each output dot product. All operands and
// accumulators stay in float, including the generator and its tanh.
template<int H, int Threads>
__device__ __forceinline__ void project(const float* hidden, const float* head,
                                        float* out) {
    const int lane = threadIdx.x%16;
    #pragma unroll
    for (int j = threadIdx.x/16; j < 64; j += Threads/16) {
        float z = 0;
        #pragma unroll
        for (int k = 0; k < H; k += 16)
            z = fmaf(hidden[k+lane],head[j*H+k+lane],z);
        #pragma unroll
        for (int d = 8; d; d >>= 1)
            z += __shfl_down_sync(mask,z,d,16);
        if (lane == 0) out[j] = z;
    }
}

template<bool Gen, int Threads>
__global__ void baseline(const Byte* x, const float* p, float* out) {
    constexpr int H = Gen ? 128 : 64;
    __shared__ float hidden[H];
    [[maybe_unused]] __shared__ float rows[Gen ? 9*128 : 1];
    const int t = threadIdx.x;
    x += size_t(blockIdx.x)*9;
    out += size_t(blockIdx.x)*64;
    if (invalid(x)) {
        if (t < 64) out[t] = CUDART_NAN_F;
        return;
    }
    if constexpr (Gen) {
        const float* map = p + 64*26;
        const float* scale = map + 9*26*128;
        // Only the nine selected 128-vectors are evaluated for this window.
        for (int a = t; a < 9*128; a += Threads) {
            const int pos = a/128;
            const float* coord = p + x[pos]*26;
            const float* col = map + pos*26*128 + a%128;
            float dot = 0;
            #pragma unroll
            for (int k = 0; k < 26; ++k)
                dot = fmaf(coord[k],col[k*128],dot);
            rows[a] = tanhf(dot)*scale[a];
        }
        __syncthreads();
    }
    if (t < H) {
        float z = 0;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            if constexpr (Gen) z += rows[i*H+t];
            else z += p[(i*64+x[i])*H+t];
        }
        hidden[t] = fmaxf(z,0.f);
    }
    __syncthreads();
    project<H,Threads>(hidden,p+(40960-64*H),out);
}

// Four groups of 64 threads compute h @ A. Each warp reads consecutive
// columns within one row of A. Both layouts put the transition for input
// position i at block i. Block zero holds u. State also stores g at block 1.
template<bool Elman>
__global__ void recurrent(const Byte* x, const float* p, float* out) {
    constexpr int size = 64*64;
    __shared__ float hidden[64];
    __shared__ float part[4][64];
    const int t = threadIdx.x;
    const int col = t%64, group = t/64;
    x += size_t(blockIdx.x)*9;
    out += size_t(blockIdx.x)*64;
    if (invalid(x)) {
        if (t < 64) out[t] = CUDART_NAN_F;
        return;
    }
    if (t < 64) {
        float h = p[x[0]*64+col];
        if constexpr (!Elman) {
            const int a = x[1]*64+col;
            h = fmaf(h,p[size+a],p[a]);
        }
        hidden[col] = h;
    }
    __syncthreads();
    #pragma unroll
    for (int i = Elman ? 1 : 2; i < 9; ++i) {
        const float* mat = p + i*size;
        float subtotal = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int row = group*16 + k;
            subtotal = fmaf(hidden[row],mat[row*64+col],subtotal);
        }
        part[group][col] = subtotal;
        __syncthreads();
        if (t < 64) {
            const int a = x[i]*64+col;
            const float dot = (part[0][col]+part[1][col]) + (part[2][col]+part[3][col]);
            if constexpr (Elman)
                hidden[col] = tanhf(p[a]+dot);
            else
                hidden[col] = fmaf(dot,p[size+a],p[a]);
        }
        __syncthreads();
    }
    project<64,256>(hidden,p+9*size,out);
}
}

extern "C" __declspec(dllexport) int logits22(
    const Byte* x, const float* params, float* out, int n, int kind, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    switch (kind) {
        case 0: chain<<<(n-1)/4+1,128,0,stream>>>(x,params,out,n); break;
        case 1: baseline<false,256><<<n,256,0,stream>>>(x,params,out); break;
        case 2: baseline<true,384><<<n,384,0,stream>>>(x,params,out); break;
        case 3: recurrent<false><<<n,256,0,stream>>>(x,params,out); break;
        case 4: recurrent<true><<<n,256,0,stream>>>(x,params,out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}


