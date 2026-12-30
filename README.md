# TensorTonic Solutions

Welcome to my TensorTonic solutions repository!

Here you'll find my solutions to various machine learning and deep learning problems from [TensorTonic](https://tensortonic.com).

## What is TensorTonic?

TensorTonic is a platform where you can implement core algorithms of Machine Learning from scratch.

This repository contains my personal solutions to these problems, automatically synchronized from the platform.

<!-- tensortonic:start -->
# Sisheng Zhang's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com/?utm_source=github&utm_medium=community&utm_campaign=solutions).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/1422634584.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description |
|---|---|
| [Argmax](https://www.tensortonic.com/problems/argmax?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a parallel CUDA argmax reduction that returns the lowest index when multiple elements share the maximum. |
| [Argmin](https://www.tensortonic.com/problems/argmin?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a parallel CUDA argmin reduction that returns the lowest index when multiple elements share the minimum. |
| [1D Convolution](https://www.tensortonic.com/problems/conv-1d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement 1D cross-correlation in CUDA with one thread per output element and register accumulation over the kernel. |
| [2D Convolution](https://www.tensortonic.com/problems/conv-2d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement 2D cross-correlation in CUDA with a two-dimensional grid, row-major indexing, and per-output accumulation. |
| [3D Convolution](https://www.tensortonic.com/problems/conv-3d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement naive 3D cross-correlation in CUDA with a three-dimensional launch grid and row-major flattened indexing. |
| [Cross-Entropy Loss](https://www.tensortonic.com/problems/cross-entropy?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement numerically stable mean cross-entropy loss in CUDA using row-wise log-sum-exp and batch reduction. |
| [Cosine Similarity](https://www.tensortonic.com/problems/cuda-cosine-similarity?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute cosine similarity in CUDA by reducing the dot product and both vector norms into one scalar result. |
| [Dot Product](https://www.tensortonic.com/problems/cuda-dot-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a multi-block CUDA dot-product reduction that combines partial sums into one scalar output. |
| [GELU](https://www.tensortonic.com/problems/cuda-gelu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement exact GELU activation in CUDA with one thread per element and the device error-function intrinsic. |
| [Leaky ReLU](https://www.tensortonic.com/problems/cuda-leaky-relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Leaky ReLU activation in CUDA with one thread per element, bounds checks, and a configurable negative slope. |
| [Matrix Transpose](https://www.tensortonic.com/problems/cuda-matrix-transpose?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement matrix transpose in CUDA with a two-dimensional launch grid, row-major buffers, and bounds-checked writes. |
| [Dropout](https://www.tensortonic.com/problems/dropout?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement inverted dropout in CUDA using a supplied binary mask and scaling retained elements by the keep probability. |
| [Fused Bias, GELU and Residual](https://www.tensortonic.com/problems/fused-bias-gelu-and-residual?utm_source=github&utm_medium=community&utm_campaign=solutions) | Practice Fused Bias, GELU and Residual in CUDA with example inputs, GPU tests and reference kernels. |
| [Matrix-Vector Multiplication](https://www.tensortonic.com/problems/gemv?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement row-major CUDA matrix-vector multiplication with one thread computing each output row. |
| [Hadamard Product](https://www.tensortonic.com/problems/hadamard-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement elementwise matrix multiplication in CUDA using a two-dimensional grid and row-major bounds-checked indexing. |
| [Histogram](https://www.tensortonic.com/problems/histogram?utm_source=github&utm_medium=community&utm_campaign=solutions) | Practice Histogram in CUDA with example inputs, GPU tests and reference kernels. |
| [L1 Normalization](https://www.tensortonic.com/problems/l1-normalize?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement CUDA L1 vector normalization by reducing absolute values and dividing each element by the resulting norm. |
| [L2 Normalization](https://www.tensortonic.com/problems/l2-normalize?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement CUDA L2 vector normalization by reducing squared values and dividing each element by the resulting norm. |
| [Layer Normalization](https://www.tensortonic.com/problems/layer-norm?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement fused row-wise LayerNorm in CUDA with shared-memory mean and variance reduction, affine scale, and bias. |
| [Matrix Addition](https://www.tensortonic.com/problems/matrix-addition?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement elementwise matrix addition in CUDA with a two-dimensional grid, row-major indexing, and bounds checks. |
| [Matrix Multiplication](https://www.tensortonic.com/problems/matrix-multiplication?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement row-major matrix multiplication in CUDA with one thread per output element and inner-product accumulation. |
| [Max of Array](https://www.tensortonic.com/problems/max-of-array?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a multi-block CUDA maximum reduction that combines block-local maxima into one scalar output. |
| [Max Pool 2D](https://www.tensortonic.com/problems/max-pool-2d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement 2D max pooling in CUDA with one thread per output, configurable windows and strides, and row-major indexing. |
| [Mean and Variance](https://www.tensortonic.com/problems/mean-variance?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute population mean and variance in CUDA with device-side reductions and synchronized scalar outputs. |
| [Min of Array](https://www.tensortonic.com/problems/min-of-array?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a multi-block CUDA minimum reduction that combines block-local minima into one scalar output. |
| [Outer Product](https://www.tensortonic.com/problems/outer-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a vector outer product in CUDA with a two-dimensional grid, row-major output, and bounds-checked indexing. |
| [Parallel Prefix Sum](https://www.tensortonic.com/problems/parallel-prefix-sum?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute an inclusive prefix sum in CUDA and handle running totals across thread block boundaries. |
| [ReLU](https://www.tensortonic.com/problems/relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement ReLU activation in CUDA with one thread per element, bounds checks, and branch-efficient rectification. |
| [RMS Normalization](https://www.tensortonic.com/problems/rms-norm?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement row-wise RMS normalization in CUDA with sum-of-squares reduction, numerical stability, and learnable scaling. |
| [Run-Length Encoding](https://www.tensortonic.com/problems/run-length-encoding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Practice Run-Length Encoding in CUDA with example inputs, GPU tests and reference kernels. |
| [Scaled Dot-Product Attention](https://www.tensortonic.com/problems/scaled-dot-product-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement single-head scaled dot-product attention in CUDA with stable row-wise softmax and value aggregation. |
| [Sigmoid](https://www.tensortonic.com/problems/sigmoid?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement sigmoid activation in CUDA with one thread per element, device exponential math, and bounds-checked memory access. |
| [Softmax](https://www.tensortonic.com/problems/softmax?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement numerically stable CUDA softmax over a vector using global maximum and normalization reductions. |
| [Stable Stream Compaction](https://www.tensortonic.com/problems/stable-stream-compaction?utm_source=github&utm_medium=community&utm_campaign=solutions) | Practice Stable Stream Compaction in CUDA with example inputs, GPU tests and reference kernels. |
| [Sum of Array](https://www.tensortonic.com/problems/sum-of-array?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a multi-block CUDA sum reduction that combines partial block sums into one scalar output. |
| [Swish](https://www.tensortonic.com/problems/swish?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement fused Swish or SiLU activation in CUDA with one thread per element and device exponential math. |
| [Tanh](https://www.tensortonic.com/problems/tanh?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement hyperbolic tangent activation in CUDA with one thread per element, device intrinsic math, and bounds checks. |
| [Tiled Matrix Multiplication](https://www.tensortonic.com/problems/tiled-matmul?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement shared-memory tiled matrix multiplication in CUDA with synchronized tile loads and partial-tile handling. |
| [Vector Addition](https://www.tensortonic.com/problems/vector-addition?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement bounds-checked pointwise vector addition in CUDA with one thread per output element. |
| [Vector Subtraction](https://www.tensortonic.com/problems/vector-subtract?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement bounds-checked pointwise vector subtraction in CUDA with one thread per output element. |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/1422634584?utm_source=github&utm_medium=community&utm_campaign=solutions)
<!-- tensortonic:end -->
