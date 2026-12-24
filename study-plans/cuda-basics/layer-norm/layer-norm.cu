#include <cuda_runtime.h>
#include <math.h>

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    // Write code here
    __shared__ float mu[256], sigma2[256];
    int bid = blockIdx.x, tid = threadIdx.x;
    float local_mu = 0.0f, local_sigma2 = 0.0f;
    
    for (int j = tid; j < N; j += blockDim.x) {
        local_mu += input[bid * N + j];
    }
    mu[tid] = local_mu;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) mu[tid] += mu[tid + st];
        __syncthreads();
    }
    // mu[0] 为 mu_i
    if (tid == 0)
        mu[0] /= N;
    __syncthreads();
    
    for (int j = tid; j < N; j += blockDim.x) {
        local_sigma2 += (input[bid * N + j] - mu[0]) * (input[bid * N + j] - mu[0]);
    }
    sigma2[tid] = local_sigma2;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) sigma2[tid] += sigma2[tid + st];
        __syncthreads();
    }
    // sigma2[0] 为 sigma2_i
    if (tid == 0)
        sigma2[0] /= N;
    __syncthreads();

    for (int j = tid; j < N; j += blockDim.x) {
        output[bid * N + j] = ((input[bid * N + j] - mu[0]) / sqrtf(sigma2[0] + eps)) * gamma[j] + beta[j];
    }
}

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    layer_norm_kernel<<<blocks, threads>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}
