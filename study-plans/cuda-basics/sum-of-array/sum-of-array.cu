#include <cuda_runtime.h>

__global__ void sum_kernel(const float* input, float* result, int N) {
    // Write code here
    __shared__ float s_buf[256];
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int bid = blockIdx.x;

    s_buf[threadIdx.x] = (tid < N) ? input[tid] : 0.0f;
    __syncthreads();
    
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st && tid < N) {
            s_buf[threadIdx.x] += s_buf[threadIdx.x + st];
        }    
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, s_buf[0]);
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
