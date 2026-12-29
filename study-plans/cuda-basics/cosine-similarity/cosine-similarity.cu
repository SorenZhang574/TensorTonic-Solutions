#include <cuda_runtime.h>
#include <math.h>

__global__ void cosine_partials_kernel(const float* A, const float* B, double* scratch, int N) {
    // Write code here
    __shared__ double s[3][256];
    int blocks = gridDim.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    s[0][tid] = 0.0f;
    s[1][tid] = 0.0f;
    s[2][tid] = 0.0f;

    for (int i = gid; i < N; i += gridDim.x * blockDim.x) {
        s[0][tid] += static_cast<double>(A[i]) * static_cast<double>(B[i]);
        s[1][tid] += static_cast<double>(A[i]) * static_cast<double>(A[i]);
        s[2][tid] += static_cast<double>(B[i]) * static_cast<double>(B[i]);
    }
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            s[0][tid] += s[0][tid + st];
            s[1][tid] += s[1][tid + st];
            s[2][tid] += s[2][tid + st];
        }
        __syncthreads();
    }

    if (tid == 0) {
        scratch[blockIdx.x] = s[0][0];
        scratch[blocks + blockIdx.x] = s[1][0];
        scratch[2 * blocks + blockIdx.x] = s[2][0];
    }
}

__global__ void cosine_finalize_kernel(const double* scratch, float* result, int blocks) {
    // Write code here
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        double dot = 0.0, normA = 0.0, normB = 0.0;
        for (int i = 0; i < blocks; i++) {
            dot += scratch[i];
            normA += scratch[blocks + i];
            normB += scratch[2 * blocks + i];
        }
        result[0] = static_cast<float>(dot / (sqrt(normA) * sqrt(normB)));
    }
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;

    double* scratch;
    cudaMalloc(&scratch, 3 * blocks * sizeof(double));
    cudaMemset(scratch, 0, 3 * blocks * sizeof(double));
    cosine_partials_kernel<<<blocks, threads>>>(A, B, scratch, N);
    cosine_finalize_kernel<<<1, 1>>>(scratch, result, blocks);
    cudaDeviceSynchronize();
    cudaFree(scratch);
}
