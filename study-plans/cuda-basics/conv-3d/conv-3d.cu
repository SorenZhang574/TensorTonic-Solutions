#include <cuda_runtime.h>

__global__ void conv3d_kernel(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    // Write code here
    int d = blockIdx.z * blockDim.z + threadIdx.z;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;

    if (d < outD && i < outH && j < outW) {
        float acc = 0.0f;
        for (int a = 0; a < kD; a++) {
            for (int b = 0; b < kH; b++) {
                for (int c = 0; c < kW; c++) {
                    acc += input[(d + a) * H * W + (i + b) * W + (j + c)] * kernel[a * kH * kW + b * kW + c];
                }
            }
        }
        output[d * outH * outW + i * outW + j] = acc;
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(8, 8, 8);
    dim3 blocks((outW + 7) / 8, (outH + 7) / 8, (outD + 7) / 8);
    conv3d_kernel<<<blocks, threads>>>(input, kernel, output, D, H, W, kD, kH, kW);
    cudaDeviceSynchronize();
}
