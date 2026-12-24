#include <cuda_runtime.h>

__global__ void leaky_relu_kernel(const float* input, float* output, float alpha, int N) {
    // Write the float32 results into output; this kernel returns no value.
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid < N) {
        float x = input[tid];
        output[tid] = fmaxf(x, 0.0f) + alpha * fminf(x, 0.0f);
    }
}

extern "C" void solve(const float* input, float* output, float alpha, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    leaky_relu_kernel<<<blocks, threads>>>(input, output, alpha, N);
    cudaDeviceSynchronize();
}