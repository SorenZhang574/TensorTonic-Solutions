#include <cuda_runtime.h>
#include <float.h>

__global__ void reduce_max(const float *in, float *out, int N) {
    __shared__ float s[256];
    int tid = threadIdx.x;
    float v = -FLT_MAX;
    
    for (int i = tid; i < N; i += blockDim.x) {
        v = fmaxf(v, in[i]);
    }
    s[tid] = v;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) s[tid] = fmaxf(s[tid], s[tid + st]);
        __syncthreads();
    }

    if (tid == 0) *out = s[0];
}

__global__ void exp_sum(const float *in, float *out, float *maxv, float *sumv, int N) {
    __shared__ float s[256];
    int tid = threadIdx.x;
    float m = *maxv;
    float localSum = 0.0f;

    for (int i = tid; i < N; i += blockDim.x) {
        float val = expf(in[i] - m);
        out[i] = val;
        localSum += val;
    }
    s[tid] = localSum;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) s[tid] += s[tid + st];
        __syncthreads();
    }
    if (tid == 0) *sumv = s[0];
}

__global__ void softmax(float *sumv, float *out, int N) {
    int tid = threadIdx.x;

    for (int i = tid; i < N; i += blockDim.x) {
        out[i] /= *sumv;
    }
}


extern "C" void solve(const float* input, float* output, int N) {
    float *d_max, *d_sum;
    cudaMalloc(&d_max, sizeof(float));
    cudaMalloc(&d_sum, sizeof(float));

    reduce_max<<<1, 256>>>(input, d_max, N);
    exp_sum<<<1, 256>>>(input, output, d_max, d_sum, N);
    softmax<<<1, 256>>>(d_sum, output, N);
    
    cudaDeviceSynchronize();
    cudaFree(d_max);
    cudaFree(d_sum);
}