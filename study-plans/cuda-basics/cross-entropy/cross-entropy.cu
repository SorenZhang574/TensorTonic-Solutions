#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void cross_entropy_row_kernel(const float* logits, const int* target, float* loss, int B, int C) {
    // Write code here
    __shared__ float s[256];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    s[tid] = (tid < C) ? logits[bid * C + tid] : -INT_MAX;
    for (int i = tid; i < C; i += blockDim.x) {
        s[tid] = fmaxf(s[tid], logits[bid * C + i]);
    }
    __syncthreads();
    
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) 
            s[tid] = fmaxf(s[tid], s[tid + st]);
        __syncthreads();
    }

    float maxLogit = s[0];
    __syncthreads();

    float acc = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        acc += expf(logits[bid * C + i] - maxLogit);
    }
    s[tid] = acc;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) 
            s[tid] += s[tid + st];
        __syncthreads();
    }

    if (tid == 0) {
        int t = target[bid];
        float row_loss = maxLogit - logits[bid * C + t] + logf(s[0]);
        atomicAdd(loss, row_loss);
    }
}

__global__ void cross_entropy_finalize_kernel(float* loss, int B) {
    // Write code here
    if (threadIdx.x == 0 && blockIdx.x == 0 && B > 0) {
        loss[0] /= static_cast<float>(B);
    }
}

extern "C" void solve(const float* logits, const int* target, float* loss, int B, int C) {
    cudaMemset(loss, 0, sizeof(float));

    int threads = 256;
    dim3 blocks(B);
    cross_entropy_row_kernel<<<blocks, threads>>>(logits, target, loss, B, C);
    cross_entropy_finalize_kernel<<<1, 1>>>(loss, B);
    cudaDeviceSynchronize();
}