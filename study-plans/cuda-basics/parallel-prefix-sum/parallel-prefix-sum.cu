#include <cuda_runtime.h>

__global__ void block_prefix_sum_kernel(const int* input, int* output, int* block_sums, int N) {
    __shared__ int s[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    s[tid] = (gid < N) ? input[gid] : 0;
    __syncthreads();

    // 块内前缀和
    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        int val = (tid >= offset) ? s[tid - offset] : 0;
        __syncthreads();
        s[tid] += val;
        __syncthreads();
    }

    if (gid < N) {
        output[gid] = s[tid];
    }

    if (block_sums != nullptr && tid == blockDim.x - 1) {
        block_sums[blockIdx.x] = s[tid];
    }
}

__global__ void grid_prefix_sum_kernel(int* output, const int* block_sums_prefix, int N) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0 && gid < N) {
        output[gid] += block_sums_prefix[blockIdx.x - 1];
    }
}

extern "C" void solve(const int* input, int* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    int* block_sums = nullptr;
    int* block_sums_prefix = nullptr;

    cudaMalloc(&block_sums, blocks * sizeof(int));
    cudaMalloc(&block_sums_prefix, blocks * sizeof(int));

    block_prefix_sum_kernel<<<blocks, threads>>>(input, output, block_sums, N);
    block_prefix_sum_kernel<<<1, threads>>>(block_sums, block_sums_prefix, nullptr, blocks);
    grid_prefix_sum_kernel<<<blocks, threads>>>(output, block_sums_prefix, N);
    
    cudaDeviceSynchronize();
    cudaFree(block_sums);
    cudaFree(block_sums_prefix);
}