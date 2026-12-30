#include <cuda_runtime.h>

__global__ void kernel(const int* values, int* output, int N) {
    // Write the count and the positive values in input order.
    __shared__ int s[256];
    int tid = threadIdx.x;
    int total = 0;

    for (int n = 0; n < N; n += blockDim.x) {
        int gid = n + tid;
        int flag = (gid < N && values[gid] > 0) ? 1 : 0;
        s[tid] = flag;
        __syncthreads();

        for (int offset = 1; offset < blockDim.x; offset <<= 1) {
            int val = 0;
            if (tid >= offset) {
                val = s[tid - offset];
            }
            __syncthreads();
            s[tid] += val;
            __syncthreads();
        }

        if (flag == 1) {
            output[total + s[tid]] = values[gid]; // output[1,...,K]
        }
        total += s[blockDim.x - 1];
        __syncthreads();
    }

    if (tid == 0) {
        output[0] = total;
    }
}

extern "C" void solve(const int* values, int* output, int N) {
    cudaMemset(output, 0, (N + 1) * sizeof(int));
    kernel<<<1, 256>>>(values, output, N);
    cudaDeviceSynchronize();
}