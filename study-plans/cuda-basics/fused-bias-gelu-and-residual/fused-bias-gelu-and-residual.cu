#include <cuda_runtime.h>

__global__ void kernel(const float* X, const float* bias, const float* residual, float* output,
                       int M, int N) {
    // Compute one output per valid matrix position.
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int col = gid % N;

    if (gid < M * N) {
        float z = X[gid] + bias[col];
        float gelu = (z / 2) * (1 + erff(z / sqrtf(2)));;
        output[gid] = gelu + residual[gid];
    }
}

extern "C" void solve(const float* X, const float* bias, const float* residual, float* output,
                      int M, int N) {
    kernel<<<(M * N + 255) / 256, 256>>>(X, bias, residual, output, M, N);
    cudaDeviceSynchronize();
}