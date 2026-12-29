#include <cuda_runtime.h>

__global__ void kernel(const int* values, int* output, int N, int bins) {
    // Count the occurrences of each bin index.
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ int s[256];

    if (tid < bins) {
        s[tid] = 0;
    }
    __syncthreads();

    if (gid < N) {
        int bin = values[gid];
        if (bin >= 0 && bin < bins) {
            atomicAdd(&s[bin], 1);
        }
    }
    __syncthreads();

    if (tid < bins && s[tid] > 0) {
        atomicAdd(&output[tid], s[tid]);
    }
}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    kernel<<<(N + 255) / 256, 256>>>(values, output, N, bins);
    cudaDeviceSynchronize();
}