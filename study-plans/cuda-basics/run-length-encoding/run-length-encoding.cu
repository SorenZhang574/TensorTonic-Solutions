#include <cuda_runtime.h>

__global__ void kernel(const int* values, int* output, int N) {
    // Write the run count and the value-length pairs.
    __shared__ int s[256];
    int tid = threadIdx.x;
    int total = 0;

    for (int base = 0; base < N; base += blockDim.x) {
        int gid = base + tid;

        // 1. Predicate
        int is_start = 0;
        if (gid < N)
            is_start = (gid == 0 || values[gid] != values[gid - 1]) ? 1 : 0;
        s[tid] = is_start;
        __syncthreads();

        // 2. Scan
        for (int offset = 1; offset < blockDim.x; offset <<= 1) {
            if (tid >= offset)
                s[tid] += s[tid - offset];
            __syncthreads();
        }

        // 3. Scatter
        if (is_start == 1) {
            int r = total + s[tid];
            output[2 * r - 1] = values[gid];
            output[2 * r] = gid;
        }

        total += s[blockDim.x - 1];
        __syncthreads();
    }

    if (tid == 0) {
        output[0] = total;
    }
    __syncthreads();

    for (int base = 0; base < total; base += blockDim.x) {
        int i = base + tid;
        int len = 0;
        if (i < total) {
            int start = output[2 * (i + 1)];
            int next_start = (i + 1 < total) ? output[2 * (i + 2)] : N;
            len = next_start - start;
        }
        __syncthreads();
        if (i < total) {
            output[2 * (i + 1)] = len;
        }
        __syncthreads();
    }
}

extern "C" void solve(const int* values, int* output, int N) {
    cudaMemset(output, 0, (2 * N + 1) * sizeof(int));
    kernel<<<1, 256>>>(values, output, N);
    cudaDeviceSynchronize();
}