#include <cuda_runtime.h>
#include <math.h>

__global__ void rms_kernel(const float *in, float *out, int N, float eps) {
    __shared__ double buf[256];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    
    double local_sum = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) {
        double x = static_cast<double>(in[bid * N + j]);
        local_sum += x * x;
    }

    buf[tid] = local_sum;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            buf[tid] += buf[tid + st];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[bid] = static_cast<float>(sqrt(buf[0] / N + eps));
    }
}

__global__ void norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps, float *rms) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    for (int j = tid; j < N; j += blockDim.x) {
        output[row * N + j] = input[row * N + j] / rms[row] * gamma[j];
    }
}

extern "C" void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    float *rms;
    cudaMalloc(&rms, M * sizeof(float));

    int threads = 256;
    dim3 blocks(M);
    rms_kernel<<<blocks, threads>>>(input, rms, N, eps);
    norm_kernel<<<blocks, threads>>>(input, gamma, output, M, N, eps, rms);

    cudaDeviceSynchronize();
    cudaFree(rms);
}