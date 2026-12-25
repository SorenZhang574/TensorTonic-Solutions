#include <cuda_runtime.h>
#include <math.h>

__global__ void reduce_abs_sum(const float* input, double* sumv, int N) {
    // Write code here
    int tid = threadIdx.x;
    __shared__ float s[256];

    float local_sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        local_sum += (input[i] < 0) ? -input[i] : input[i];
    }
    s[tid] = local_sum;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st)
            s[tid] += s[tid + st];
    }
    __syncthreads();

    if (tid == 0)
        *sumv = s[0];
}

__global__ void divide_by_scalar(const float* input, float* output, const double* sumv, int N) {
    // Write code here
    int gid = blockDim.x * blockIdx.x + threadIdx.x;

    if (gid < N) 
        output[gid] = input[gid] / *sumv;
}

extern "C" void solve(const float* input, float* output, int N) {
    double* d_sum;
    cudaMalloc(&d_sum, sizeof(double));
    cudaMemset(d_sum, 0, sizeof(double));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    reduce_abs_sum<<<1, threads>>>(input, d_sum, N);
    divide_by_scalar<<<blocks, threads>>>(input, output, d_sum, N);

    cudaDeviceSynchronize();
    cudaFree(d_sum);
}
