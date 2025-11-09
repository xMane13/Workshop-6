# GPU Histogram Workshop

This repository contains the implementations and measurements for a GPU-based
histogram workshop. The goal is to compare different approaches to compute a
1D histogram in parallel on the GPU, focusing on atomic operations, shared
memory usage, and performance across multiple frameworks.

## Contents

- `Activity1.cu`  
  CUDA C/C++ implementation of the histogram:
  - Global-memory atomic kernel.
  - Shared-memory per-block histogram kernel.
  - Timing using CUDA events for multiple input sizes and verification that
    both approaches produce identical histograms.

- `Activity2.py`  
  PyCUDA implementation that mirrors the CUDA kernels:
  - Same global and shared-memory kernels compiled via `SourceModule`.
  - Host code in Python to allocate/copy data, launch kernels, and measure
    execution time with CUDA events.
  - Prints timings for different input sizes and checks correctness.

## Problem Description

Given an input array of `N` values in `[0, NUM_BINS - 1]`, the task is to
compute the histogram of occurrences on the GPU and:

- Ensure correctness under massively parallel updates.
- Compare:
  - Direct atomic updates to a global histogram.
  - Per-block histograms in shared memory followed by a global reduction.
- Measure execution times for several values of `N` and discuss scalability.

## Environment

### Activity 1 – CUDA C/C++

- Platform: LeetGPU (cloud-based environment).
- GPU: simulated NVIDIA GTX TITAN X.
- Language: CUDA C/C++.
- Timing: `cudaEventRecord` / `cudaEventElapsedTime`.

### Activity 2 – PyCUDA

- Platform: Google Colab with GPU runtime.
- GPU: NVIDIA GPU provided by Colab (e.g. Tesla T4).
- Language: Python + PyCUDA.
- Timing: CUDA events via `pycuda.driver.Event`.

## How to Run

### Activity 1 (CUDA C/C++)

1. Upload or compile `Activity1.cu` with `nvcc`:
   ```bash
   nvcc Activity1.cu -o hist_cuda
   ./hist_cuda
   ```
2. The program prints execution times for both kernels for multiple input sizes
   and verifies that the histograms match.

### Activity 2 (PyCUDA)

1. Use a Python environment with:
   - CUDA toolkit
   - `pycuda`
   - `numpy`
2. Run:
   ```bash
   python Activity2.py
   ```
3. The script prints lines of the form:
   ```text
   N, time_global_ms, time_shared_ms
   ```
   and verifies that both kernels produce identical histograms.

## Summary

The experiments show that atomic operations are required to avoid race
conditions in parallel histogram computation. The naive global-memory atomic
approach is simple but suffers from contention as `N` grows. Using per-block
histograms in shared memory reduces the number of global atomics and becomes
more efficient for larger inputs, at the cost of some synchronization and
initialization overhead. PyCUDA demonstrates that high-level Python interfaces
can achieve performance comparable to native CUDA when the underlying kernels
are well designed.
