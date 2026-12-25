#include <cuda_runtime.h>
#include <float.h>

__global__ void init_result(float* result) {
    result[0] = FLT_MAX;
}

__global__ void block_min_kernel(const float* input, float* partials, int N) {
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    __shared__ float sBuf[256];

    sBuf[tid] = (gid < N) ? input[gid] : FLT_MAX;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) 
            sBuf[tid] = fminf(sBuf[tid], sBuf[tid + st]);
        __syncthreads();
    }
    
    if (tid == 0) 
        partials[bid] = sBuf[0];
}

__global__ void grid_min_kernel(const float* partials, float* result, int N) {
    __shared__ float sBuf[256];
    int tid = threadIdx.x;
    sBuf[tid] = FLT_MAX;

    for (int i = tid; i < N; i += blockDim.x) {
        sBuf[tid] = fminf(sBuf[tid], partials[i]);
    }
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) 
            sBuf[tid] = fminf(sBuf[tid], sBuf[tid + st]);
        __syncthreads();
    }

    if (tid == 0) 
        *result = sBuf[0];
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    float* partials = nullptr;
    cudaMalloc(&partials, blocks * sizeof(float));
    
    init_result<<<1, 1>>>(result);
    block_min_kernel<<<blocks, threads>>>(input, partials, N);
    grid_min_kernel<<<1, threads>>>(partials, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(partials);
}
