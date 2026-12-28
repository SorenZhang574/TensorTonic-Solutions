#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#define TILE_SIZE 16

__global__ void scores_kernel(const float* Q, const float* K, float* scores, int N, int D) {
    // Write code here
    float sqrtD = sqrtf(D);

    __shared__ float q[16][16];
    __shared__ float k[16][16];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int numTiles = (D + TILE_SIZE - 1) / TILE_SIZE;

    float acc = 0.0f;
    for (int d = 0; d < numTiles; d++) {
        int qCol = d * TILE_SIZE + threadIdx.x;
        int kRow = blockIdx.x * TILE_SIZE + threadIdx.y;
        int kCol = d * TILE_SIZE + threadIdx.x;
        q[threadIdx.y][threadIdx.x] = (row < N && qCol < D) ? Q[row * D + qCol] : 0.0f;
        k[threadIdx.y][threadIdx.x] = (kRow < N && qCol < D) ? K[kRow * D + kCol] : 0.0f;
        __syncthreads();

        for (int i = 0; i < TILE_SIZE; i++) {
            acc += q[threadIdx.y][i] * k[threadIdx.x][i];
        }
        __syncthreads();
    }

    if (row < N && col < N) {
        scores[row * N + col] = acc / sqrtD;
    }
}

__global__ void softmax_rows_kernel(float* scores, int N) {
    // Write code here
    int i = blockIdx.x;
    int j = threadIdx.x;
    __shared__ float s[256];

    s[j] = (i < N && j < N) ? scores[i * N + j]: -FLT_MAX;
    if (i < N) {
        for (int k = j; k < N; k += blockDim.x) {
            s[j] = fmaxf(s[j], scores[i * N + k]);
        }
    }
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (j < st) 
            s[j] = fmaxf(s[j], s[j + st]);
        __syncthreads();
    }
    
    float lineMax = s[0], lineSum = 0.0f;
    __syncthreads();
    
    if (i < N) {
        for (int k = j; k < N; k += blockDim.x) {
            lineSum += expf(scores[i * N + k] - lineMax);
        }
    }
    s[j] = lineSum;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (j < st) 
            s[j] += s[j + st];
        __syncthreads();
    }
    lineSum = s[0];

    if (i < N && j < N) {
        for (int k = j; k < N; k += blockDim.x) {
            scores[i * N + k] = expf(scores[i * N + k] - lineMax) / lineSum;
        }
    }
}

__global__ void av_kernel(const float* attn, const float* V, float* output, int N, int D) {
    // Write code here
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sV[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y; 
    int col = blockIdx.x * TILE_SIZE + threadIdx.x; 
    int numTiles = (N + TILE_SIZE - 1) / TILE_SIZE;  

    float acc = 0.0f;
    for (int t = 0; t < numTiles; t++) {
        int aCol = t * TILE_SIZE + threadIdx.x;
        int vRow = t * TILE_SIZE + threadIdx.y;

        sA[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? attn[row * N + aCol] : 0.0f;
        sV[threadIdx.y][threadIdx.x] = (vRow < N && col < D) ? V[vRow * D + col] : 0.0f;
        __syncthreads();

        for (int i = 0; i < TILE_SIZE; i++) {
            acc += sA[threadIdx.y][i] * sV[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < N && col < D) {
        output[row * D + col] = acc;
    }
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int N, int D) {
    float* scores;
    cudaMalloc(&scores, (size_t)N * N * sizeof(float));

    dim3 sThreads(16, 16);
    dim3 sBlocks((N + 15) / 16, (N + 15) / 16);
    scores_kernel<<<sBlocks, sThreads>>>(Q, K, scores, N, D);

    softmax_rows_kernel<<<N, 256>>>(scores, N);

    dim3 oThreads(16, 16);
    dim3 oBlocks((D + 15) / 16, (N + 15) / 16);
    av_kernel<<<oBlocks, oThreads>>>(scores, V, output, N, D);

    cudaDeviceSynchronize();
    cudaFree(scores);
}