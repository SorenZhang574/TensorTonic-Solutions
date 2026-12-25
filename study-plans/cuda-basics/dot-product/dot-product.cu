#include <cuda_runtime.h>

__global__ void dot_kernel(const float* A, const float* B, float* result, int N) {
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ float sBuf[256];

    float local_sum = 0.0f;
    for (int i = gid; i < N; i += gridDim.x * blockDim.x) {
        local_sum += A[i] * B[i];
    }
    sBuf[tid] = local_sum;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) 
            sBuf[tid] += sBuf[tid + st];
        __syncthreads();
    }

    if (tid == 0) 
        atomicAdd(result, sBuf[0]);
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    dot_kernel<<<blocks, threads>>>(A, B, result, N);
    cudaDeviceSynchronize();
}
