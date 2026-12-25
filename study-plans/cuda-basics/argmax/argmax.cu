#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>

__global__ void argmax_kernel(const float* input, float* block_vals, int* block_idxs, int N) {
    // Write code here
    int tid = threadIdx.x;
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__ float s_vals[256];
    __shared__ int s_idxs[256];

    s_vals[tid] = gid < N ? input[gid] : -FLT_MAX;
    s_idxs[tid] = gid < N ? gid : INT_MAX;
    __syncthreads();
    
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            // float temp = 0.0f;
            if (s_vals[tid] < s_vals[tid + st] || s_vals[tid] == s_vals[tid + st] && s_idxs[tid] > s_idxs[tid + st]) {
                s_vals[tid] = s_vals[tid + st];
                s_idxs[tid] = s_idxs[tid + st];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_vals[blockIdx.x] = s_vals[0];
        block_idxs[blockIdx.x] = s_idxs[0];
    }
}

__global__ void argmax_finalize_kernel(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
    // Write code 
    int tid = threadIdx.x;
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__ float s_vals[256];
    __shared__ int s_idxs[256];
    s_vals[tid] = tid < num_blocks ? block_vals[tid] : -FLT_MAX;
    s_idxs[tid] = tid < num_blocks ? block_idxs[tid] : INT_MAX;
    __syncthreads();

    for (int i = tid; i < num_blocks; i += blockDim.x) {
        if (s_vals[tid] < block_vals[i] || s_vals[tid] == block_vals[i] && s_idxs[tid] > block_idxs[i]) {
            s_vals[tid] = block_vals[i];
            s_idxs[tid] = block_idxs[i];
        }
    }
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st && (s_vals[tid] < s_vals[tid + st] || s_vals[tid] == s_vals[tid + st] && s_idxs[tid] > s_idxs[tid + st])){
            s_vals[tid] = s_vals[tid + st];
            s_idxs[tid] = s_idxs[tid + st];
        }
        __syncthreads();
    }

    if (tid == 0)
        result[0] = s_idxs[0];
}

extern "C" void solve(const float* input, int* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    float* block_vals = nullptr;
    int* block_idxs = nullptr;
    cudaMalloc(&block_vals, blocks * sizeof(float));
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmax_kernel<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmax_finalize_kernel<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}
