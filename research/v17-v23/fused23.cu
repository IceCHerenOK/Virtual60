// V23: one CTA per input vector. Only the small contractions are materialized.
// Ordered pairs (r,s) and (s,r) are identical, so compute the triangle once.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int N = 10, D = 8, R = 4;
constexpr int width = N*D, threads = R*width;

__device__ constexpr int left(int p) {
    return p < 4 ? p : (p < 7 ? 0 : (p < 9 ? 1 : 2));
}
__device__ constexpr int right(int p) {
    return p < 4 ? p : (p < 7 ? p-3 : (p < 9 ? p-5 : 3));
}

// Reads a row of M. Storage-offset views can be contiguous but misaligned.
template<bool Aligned>
__device__ __forceinline__ float transform(const float* row, const float* h) {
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

template<int Pairs, bool Aligned>
__global__ void pool_kernel(const float* h, const float* M, float* out) {
    // Padding keeps accesses to a fixed coordinate across modes conflict-free.
    __shared__ float v[R][N][D+1];
    __shared__ float product[Pairs][N];
    const int t = threadIdx.x;
    const int i = (t / D) % N, k = t % D;
    const size_t base = size_t(blockIdx.x)*width;
    v[t/width][i][k] = transform<Aligned>(M+t*D,h+base+i*D);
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
        out[base+t] = (D*value)/denom - 1.f;
    }
}

template<int Pairs>
void launch(const float* h, const float* M, float* out, int n, cudaStream_t stream) {
    if (reinterpret_cast<uintptr_t>(M) % alignof(float4) == 0)
        pool_kernel<Pairs,true><<<n,threads,0,stream>>>(h,M,out);
    else
        pool_kernel<Pairs,false><<<n,threads,0,stream>>>(h,M,out);
}
}

extern "C" __declspec(dllexport) int pool23(
    const float* h, const float* M, float* out, int n, int kind, cudaStream_t stream) {
    if (n <= 0 || (kind != 0 && kind != 1)) return cudaErrorInvalidValue;
    if (kind == 0) launch<10>(h,M,out,n,stream);
    else launch<4>(h,M,out,n,stream);
    return cudaGetLastError();
}
