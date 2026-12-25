#include <cuda_runtime.h>

__global__ void compute_mean_kernel(const float* input, float* mean_out, int N) {
    int tid = threadIdx.x;
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__ float s[256];

    float local_sum = 0.0f;
    for (int i = gid; i < N; i += gridDim.x * blockDim.x) {
        local_sum += input[i];
    }
    s[tid] = local_sum;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) 
            s[tid] += s[tid + st];
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(mean_out, s[0] / N);
    }
}

__global__ void mean_variance_kernel(const float* input, float* mean_out, float* var_out, int N) {
    int tid = threadIdx.x;
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__ float s[256];

    float local_sum = 0.0f;
    for (int i = gid; i < N; i += gridDim.x * blockDim.x) {
        local_sum = local_sum + (input[i] - *mean_out) * (input[i] - *mean_out);
    }
    s[tid] = local_sum;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) 
            s[tid] += s[tid + st];
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(var_out, s[0] / N);
    }
}

extern "C" void solve(const float* input, float* mean_out, float* var_out, int N) {
    // You may add kernels or change the launches while keeping the solve signature.
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(mean_out, 0, sizeof(float));
    cudaMemset(var_out, 0, sizeof(float));
    compute_mean_kernel<<<blocks, threads>>>(input, mean_out, N);
    mean_variance_kernel<<<blocks, threads>>>(input, mean_out, var_out, N);
    cudaDeviceSynchronize();
}
