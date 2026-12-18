// V23: one CTA per input vector. Only the small contractions are materialized.
// Ordered pairs (r,s) and (s,r) are identical, so compute the triangle once.
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>
#include <type_traits>

namespace {
constexpr int N = 10, D = 8, R = 4;
constexpr int width = N*D;

__device__ constexpr int left(int p) {
    return p < 4 ? p : (p < 7 ? 0 : (p < 9 ? 1 : 2));
}
__device__ constexpr int right(int p) {
    return p < 4 ? p : (p < 7 ? p-3 : (p < 9 ? p-5 : 3));
}

// Reads a row of M. Storage-offset views can be contiguous but misaligned.
template<bool Aligned, class Row>
__device__ __forceinline__ float transform(Row row, const float* h) {
    float z = 0.f;
    if constexpr (Aligned) {
        #pragma unroll
        for (int j = 0; j < D; j += 4) {
            const float4 v = *reinterpret_cast<const float4*>(row+j);
            z = fmaf(v.x,1.f+h[j],z);
            z = fmaf(v.y,1.f+h[j+1],z);
            z = fmaf(v.z,1.f+h[j+2],z);
            z = fmaf(v.w,1.f+h[j+3],z);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < D; ++j) z = fmaf(row[j],1.f+h[j],z);
    }
    return z;
}

template<int Pairs, bool Aligned, class Weights>
__device__ __forceinline__ void apply_pool(const float* h, Weights M, float* out) {
    // Padding keeps accesses to a fixed coordinate across modes conflict-free.
    __shared__ float v[R][N][D+1];
    __shared__ float product[Pairs][N];
    const int t = threadIdx.x;
    const int i = (t / D) % N, k = t % D;
    if (t < R*width) v[t/width][i][k] = transform<Aligned>(M+t*D,h+i*D);
    __syncthreads();

    // Each active warp contracts one pair. Its first ten lanes hold one
    // normalized Gram coefficient each. Never divide by a Gram entry:
    // orthogonal vectors can give a zero dot with nonzero coordinate products.
    const int p = t/32, lane = t%32;
    if (p < Pairs) {
        float gram = 0.f;
        if (lane < N) {
            #pragma unroll
            for (int a = 0; a < D; ++a)
                gram = fmaf(v[left(p)][lane][a],v[right(p)][lane][a],gram);
            gram *= 1.f/D;
        }
        float weight = p < R ? 1.f : 2.f;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float g = __shfl_sync(0xffffffffu,gram,j);
            weight *= lane == j ? 1.f : g;
        }
        if (lane < N) product[p][lane] = weight;
    }
    __syncthreads();

    if (t < width) {
        float value = 0.f;
        #pragma unroll
        for (int a = 0; a < Pairs; ++a)
            value = fmaf(v[left(a)][i][k]*v[right(a)][i][k],product[a][i],value);
        // Ten groups of eight lanes, including two groups in the last warp.
        const unsigned active = t < 64 ? 0xffffffffu : 0xffffu;
        float denom = value;
        #pragma unroll
        for (int d = 4; d; d >>= 1)
            denom += __shfl_xor_sync(active,denom,d,D);
        // The zero-norm case remains undefined (0/0), as in the reference.
        out[t] = (D*value)/denom - 1.f;
    }
}

// One block processes an entire window. Four lanes own a single GRU
// gate row, so the weights can stay in registers across the nine steps.
constexpr int input_size = 44, steps = 9, alphabet = 64;
using Byte = unsigned char;

__device__ __forceinline__ float sigmoid(float v) {
    return 1.f/(1.f+expf(-v));
}

template<int H, int Pairs, class Weights>
__global__ __launch_bounds__(1024) void evaluate(const Byte* windows, Weights p, float* out) {
    constexpr int gates = 3*H;
    constexpr int row_lanes = 4;
    constexpr int active = gates*row_lanes;
    __shared__ float input[steps][input_size], hidden[H], gate[4][H];
    __shared__ float features[H];
    const int t = threadIdx.x;
    const Byte* x = windows + size_t(blockIdx.x)*steps;
    out += size_t(blockIdx.x)*alphabet;
    unsigned bits = 0;
    #pragma unroll
    for (int i = 0; i < steps; ++i) bits |= x[i];
    if (bits >= alphabet) {
        if (t < alphabet) out[t] = CUDART_NAN_F;
        return;
    }
    // PyTorch parameters_to_vector: direct M (when present) precedes
    // embedding, w_ih, w_hh, bias_ih, bias_hh, and the bias-free head.
    const auto emb = p + (Pairs ? 2560 : 0);
    const auto wi = emb + alphabet*input_size;
    const auto wh = wi + gates*input_size;
    const auto bi = wh + gates*H;
    const auto bh = bi + gates;
    const auto head = bh + gates;
    if (t < steps*input_size)
        input[t/input_size][t%input_size] = emb[x[t/input_size]*input_size+t%input_size];
    if (t < H) hidden[t] = 0;
    const int row = t/row_lanes, lane = t%row_lanes;
    float u[input_size/row_lanes], w[H/row_lanes];
    float bias_i = 0, bias_h = 0;
    if (t < active) {
        #pragma unroll
        for (int k = 0; k < input_size/row_lanes; ++k)
            u[k] = wi[row*input_size+row_lanes*k+lane];
        #pragma unroll
        for (int k = 0; k < H/row_lanes; ++k)
            w[k] = wh[row*H+row_lanes*k+lane];
        bias_i = bi[row];
        bias_h = bh[row];
    }
    __syncthreads();
    #pragma unroll 1
    for (int i = 0; i < steps; ++i) {
        if (t < active) {
            float a = 0, b = 0;
            #pragma unroll
            for (int k = 0; k < input_size/row_lanes; ++k)
                a = fmaf(u[k],input[i][row_lanes*k+lane],a);
            #pragma unroll
            for (int k = 0; k < H/row_lanes; ++k)
                b = fmaf(w[k],hidden[row_lanes*k+lane],b);
            constexpr unsigned tail = active%32 ? 0xffffu : 0xffffffffu;
            const unsigned active_mask = t < active-active%32 ? 0xffffffffu : tail;
            #pragma unroll
            for (int d = 2; d; d >>= 1) {
                a += __shfl_down_sync(active_mask,a,d,row_lanes);
                b += __shfl_down_sync(active_mask,b,d,row_lanes);
            }
            if (lane == 0) {
                a += bias_i;
                b += bias_h;
                if (row < 2*H) gate[row/H][row%H] = sigmoid(a+b);
                else {
                    gate[2][row-2*H] = a;
                    gate[3][row-2*H] = b;
                }
            }
        }
        __syncthreads();
        if (t < H) {
            // PyTorch r,z,n ordering; the reset gate multiplies the hidden
            // projection including its own bias, never the input projection.
            float n = tanhf(fmaf(gate[0][t],gate[3][t],gate[2][t]));
            hidden[t] = fmaf(gate[1][t],hidden[t]-n,n);
        }
        __syncthreads();
    }
    if constexpr (Pairs != 0) {
        if constexpr (std::is_pointer_v<Weights>) {
            if (reinterpret_cast<uintptr_t>(p) % alignof(float4) == 0)
                apply_pool<Pairs,true>(hidden,p,features);
            else
                apply_pool<Pairs,false>(hidden,p,features);
        } else {
            apply_pool<Pairs,false>(hidden,p,features);
        }
        __syncthreads();
    }
    // Sixteen lanes cooperate on each of 64 output dot products.
    const int symbol = t/16;
    float score = 0;
    #pragma unroll
    for (int k = t%16; k < H; k += 16) {
        const float h = Pairs ? features[k] : hidden[k];
        score = fmaf(head[symbol*H+k],h,score);
    }
    #pragma unroll
    for (int d = 8; d; d >>= 1)
        score += __shfl_down_sync(0xffffffffu,score,d,16);
    if (t%16 == 0) out[symbol] = score;
}
}

#ifndef VIRTUAL60_SINGLE_MODEL
extern "C" __declspec(dllexport) int native23(
    const Byte* x, const float* p, float* out, int n, int kind, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    switch (kind) {
        case 0: evaluate<80,10><<<n,1024,0,stream>>>(x,p,out); break;
        case 1: evaluate<80,4><<<n,1024,0,stream>>>(x,p,out); break;
        case 2: evaluate<84,0><<<n,1024,0,stream>>>(x,p,out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
#endif

