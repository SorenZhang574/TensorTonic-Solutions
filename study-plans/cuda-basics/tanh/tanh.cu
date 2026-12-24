#include <cuda_runtime.h>
#include <math.h>

__global__ void tanh_kernel(const float* input, float* output, int N) {
    // Store N element-wise results in output; this kernel returns no value.
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid < N) {
        output[tid] = tanh(input[tid]);
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    tanh_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}