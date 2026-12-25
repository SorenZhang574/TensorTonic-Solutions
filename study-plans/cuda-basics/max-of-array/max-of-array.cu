#include <cuda_runtime.h>
#include <float.h>

__global__ void block_max_kernel(const float* input, float* partials, int N) {
    __shared__ float s_buf[256];
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;

    s_buf[tid] = gid < N ? input[gid] : -FLT_MAX;
    __syncthreads();
    
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st)
            s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + st]);
        __syncthreads();
    }

    if (tid == 0) {
        partials[blockIdx.x] = s_buf[0];
    }
}

__global__ void grid_max_kernel(const float* partials, float* result, int N) {
    int tid = threadIdx.x;
    __shared__ float s_buf[256];

    float v = -FLT_MAX;
    for (int i = tid; i < N; i += blockDim.x) {
        v = fmaxf(v, partials[i]);
    }
    s_buf[tid] = v;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st)
            s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + st]);
        __syncthreads();
    }

    if (tid == 0)
        *result = s_buf[0];
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    float neg_inf = -FLT_MAX;
    float *partials = nullptr;
    cudaMalloc(&partials, blocks * sizeof(float));
    cudaMemcpy(result, &neg_inf, sizeof(float), cudaMemcpyHostToDevice);
    
    block_max_kernel<<<blocks, threads>>>(input, partials, N);
    grid_max_kernel<<<1, threads>>>(partials, result, blocks);
    cudaDeviceSynchronize();
    
    cudaFree(partials);
}
