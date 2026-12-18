// Sparse distillation. All reductions use FP32, even under autocast.
// No logits-sized allocations other than the returned gradient.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdint>

namespace {
using I64 = int64_t;
constexpr int NT = 256, ITEMS = 8, TILE = NT*ITEMS;
constexpr unsigned mask = 0xffffffffu;
constexpr int GTILE = 1024;

template<bool Max>
__device__ __forceinline__ float op(float a, float b) {
    return Max ? fmaxf(a,b) : a+b;
}

template<bool Max>
__device__ __forceinline__ float reduce(float x, float* buf) {
    const int t = threadIdx.x;
    #pragma unroll
    for (int d=16; d; d/=2) x = op<Max>(x,__shfl_down_sync(mask,x,d));
    if (t%32==0) buf[t/32] = x;
    __syncthreads();
    if (t < 32) {
        float v = t < NT/32 ? buf[t] : (Max ? -CUDART_INF_F : 0.f);
        #pragma unroll
        for (int d=4; d; d/=2) v = op<Max>(v,__shfl_down_sync(mask,v,d));
        if (!t) buf[0] = v;
    }
    __syncthreads();
    return buf[0];
}

// Keep one tile in registers for both max and sum. Unused lanes do not
// contribute. Intermediate storage is two floats per tile.
template<class T>
__global__ void partial(const T* x, float* scratch, int v, int tiles) {
    __shared__ float buf[16];
    const int row = blockIdx.x/tiles;
    const int start = (blockIdx.x%tiles)*TILE+threadIdx.x;
    x += size_t(row)*v;
    float a[ITEMS], peak = -CUDART_INF_F;
    #pragma unroll
    for (int j=0; j<ITEMS; ++j) {
        int i = start+j*NT;
        a[j] = i < v ? float(x[i]) : -CUDART_INF_F;
        peak = fmaxf(peak,a[j]);
    }
    peak = reduce<true>(peak,buf);
    float sum = 0;
    #pragma unroll
    for (int j=0; j<ITEMS; ++j) sum += expf(a[j]-peak);
    sum = reduce<false>(sum,buf+8);
    if (!threadIdx.x) {
        scratch[size_t(blockIdx.x)*2] = peak;
        scratch[size_t(blockIdx.x)*2+1] = sum;
    }
}

// Merge local normalizers and coalesce repeated sparse IDs at the first
// occurrence. Slot zero is the ordinary label, so overlap is handled too.
template<class T>
__global__ void finish(const T* x, const I64* y, const int* ids, const float* prob,
                       float alpha, int v, int k, int tiles, const float* scratch,
                       float* state, float* losses) {
    __shared__ float buf[32], mass[64];
    __shared__ int index[65];
    const int row = blockIdx.x, t = threadIdx.x;
    x += size_t(row)*v;
    ids += size_t(row)*k;
    prob += size_t(row)*k;
    state += size_t(row)*(k+3);
    scratch += size_t(row)*tiles*2;
    if (t==0) index[0] = (y[row]>=0 && y[row]<v) ? int(y[row]) : -1;
    if (t<k) {
        index[t+1] = ids[t];
        mass[t] = prob[t];
    }
    float m = -CUDART_INF_F;
    for (int i=t; i<tiles; i+=NT) m = fmaxf(m,scratch[2*i]);
    m = reduce<true>(m,buf);
    float z = 0;
    for (int i=t; i<tiles; i+=NT)
        z += scratch[2*i+1]*expf(scratch[2*i]-m);
    z = reduce<false>(z,buf+8);
    const float total = reduce<false>(t<k ? mass[t] : 0.f,buf+16);
    float delta = 0;
    if (t<=k) {
        const int id = index[t];
        float add = 0.f;
        bool first = true;
        for (int j=0;j<k;++j) {
            if (index[j+1]==id) {
                add += mass[j];
                if (j+1<t) first = false;
            }
        }
        if (t && id==index[0]) first = false;
        float q = first ? alpha*add : 0.f;
        if (!t) q += fmaf(-alpha,total,1.f);
        state[t+2] = q;
        delta = (id>=0 && id<v) ? q*(m-float(x[id])) : CUDART_NAN_F;
    }
    delta = reduce<false>(delta,buf+24);
    if (!t) {
        losses[row] = logf(z)+delta;
        state[0] = isfinite(delta) ? m : CUDART_NAN_F;
        state[1] = 1.f/z;
    }
}

template<class T>
__global__ void gradient(const T* x, const I64* y, const int* ids, const float* state,
                         const float* upstream, T* grad, int n, int v, int k, int tiles) {
    __shared__ float q[GTILE];
    const int row = blockIdx.x/tiles, start = (blockIdx.x%tiles)*GTILE;
    const int t = threadIdx.x;
    state += size_t(row)*(k+3);
    #pragma unroll
    for (int j=t;j<GTILE;j+=NT) q[j] = 0.f;
    __syncthreads();
    if (t<=k) {
        const I64 id = t ? I64(ids[size_t(row)*k+t-1]) : y[row];
        if (id>=start && id<start+GTILE && state[2+t]!=0.f)
            q[id-start] = state[2+t];
    }
    __syncthreads();
    const float scale = *upstream/float(n);
    const float m = state[0], inv = state[1];
    #pragma unroll
    for (int j=t;j<GTILE;j+=NT) {
        if (start+j < v) {
            const size_t pos = size_t(row)*v+start+j;
            float p = expf(float(x[pos])-m)*inv;
            grad[pos] = T((p-q[j])*scale);
        }
    }
}

template<class T>
int run(const void* x, const I64* y, const int* ids, const float* prob, float* tmp,
        float* state, void* out, int n, int v, int k, float alpha, cudaStream_t stream) {
    if (prob) {
        const int tiles = (v+TILE-1)/TILE;
        partial<T><<<n*tiles,NT,0,stream>>>((const T*)x,tmp,v,tiles);
        auto err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        finish<T><<<n,NT,0,stream>>>((const T*)x,y,ids,prob,alpha,v,k,tiles,tmp,state,(float*)out);
    } else {
        const int tiles = (v+GTILE-1)/GTILE;
        gradient<T><<<n*tiles,NT,0,stream>>>((const T*)x,y,ids,state,tmp,(T*)out,n,v,k,tiles);
    }
    return cudaGetLastError();
}
}

extern "C" __declspec(dllexport) int kd24(
    const void* x, const I64* y, const int* ids, const float* prob, float* tmp,
    float* state, void* out, int n, int v, int k, int dtype, float alpha, cudaStream_t stream) {
    if (dtype<0 || dtype>2) return cudaErrorInvalidValue;
    auto fn = dtype==0 ? run<float> : dtype==1 ? run<half> : run<__nv_bfloat16>;
    return fn(x,y,ids,prob,tmp,state,out,n,v,k,alpha,stream);
}
