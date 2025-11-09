#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#define NUM_BINS 256
#define THREADS 256
#define BLOCKS  256

// Histograma con atomics en memoria global
__global__ void histogram_global_atomic(const unsigned char* data,
                                        int N,
                                        unsigned int* hist) {
    int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < N; i += stride) {
        unsigned char value = data[i];
        atomicAdd(&hist[value], 1);
    }
}

// Histograma con shared memory y atomics
__global__ void histogram_shared_atomic(const unsigned char* data,
                                        int N,
                                        unsigned int* hist) {
    __shared__ unsigned int local_hist[NUM_BINS];

    int tid       = threadIdx.x;
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    int stride    = blockDim.x * gridDim.x;

    // Inicializar histograma local
    for (int i = tid; i < NUM_BINS; i += blockDim.x) {
        local_hist[i] = 0;
    }
    __syncthreads();

    // Actualizar histograma local
    for (int i = global_id; i < N; i += stride) {
        unsigned char value = data[i];
        atomicAdd(&local_hist[value], 1);
    }
    __syncthreads();

    // Acumular histograma local en el global
    for (int i = tid; i < NUM_BINS; i += blockDim.x) {
        unsigned int count = local_hist[i];
        if (count > 0) {
            atomicAdd(&hist[i], count);
        }
    }
}

int main() {
    const int MIN_EXP = 18;          // 2^18
    const int MAX_EXP = 22;          // 2^22
    const int MAX_N   = 1 << MAX_EXP;

    // Datos en host
    std::vector<unsigned char> h_data(MAX_N);
    for (int i = 0; i < MAX_N; ++i) {
        h_data[i] = static_cast<unsigned char>(i % NUM_BINS);
    }

    unsigned int h_hist_global[NUM_BINS];
    unsigned int h_hist_shared[NUM_BINS];

    // Memoria en device
    unsigned char* d_data = nullptr;
    unsigned int*  d_hist = nullptr;

    cudaMalloc(&d_data, MAX_N * sizeof(unsigned char));
    cudaMalloc(&d_hist, NUM_BINS * sizeof(unsigned int));

    cudaMemcpy(d_data, h_data.data(),
               MAX_N * sizeof(unsigned char),
               cudaMemcpyHostToDevice);

    // Eventos para medición de tiempos
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    std::cout << "N, time_global_ms, time_shared_ms\n";

    for (int exp = MIN_EXP; exp <= MAX_EXP; ++exp) {
        int N = 1 << exp;

        float ms_global = 0.0f;
        float ms_shared = 0.0f;
        cudaError_t err;

        // Global atomic
        cudaMemset(d_hist, 0, NUM_BINS * sizeof(unsigned int));
        cudaEventRecord(start);
        histogram_global_atomic<<<BLOCKS, THREADS>>>(d_data, N, d_hist);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&ms_global, start, stop);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "Error global_atomic N=" << N << ": "
                      << cudaGetErrorString(err) << "\n";
            return 1;
        }
        cudaMemcpy(h_hist_global, d_hist,
                   NUM_BINS * sizeof(unsigned int),
                   cudaMemcpyDeviceToHost);

        // Shared atomic
        cudaMemset(d_hist, 0, NUM_BINS * sizeof(unsigned int));
        cudaEventRecord(start);
        histogram_shared_atomic<<<BLOCKS, THREADS>>>(d_data, N, d_hist);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&ms_shared, start, stop);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "Error shared_atomic N=" << N << ": "
                      << cudaGetErrorString(err) << "\n";
            return 1;
        }
        cudaMemcpy(h_hist_shared, d_hist,
                   NUM_BINS * sizeof(unsigned int),
                   cudaMemcpyDeviceToHost);

        // Verificación de igualdad
        bool ok = true;
        for (int i = 0; i < NUM_BINS; ++i) {
            if (h_hist_global[i] != h_hist_shared[i]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            std::cerr << "Histogram mismatch at N=" << N << "\n";
            return 1;
        }

        std::cout << N << ", "
                  << ms_global << ", "
                  << ms_shared << "\n";
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_data);
    cudaFree(d_hist);

    return 0;
}
