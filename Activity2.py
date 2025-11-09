import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

# Parámetros
NUM_BINS = 256
THREADS = 256
BLOCKS = 256

MIN_EXP = 18          # 2^18
MAX_EXP = 22          # 2^22
MAX_N   = 1 << MAX_EXP

# Datos en host
h_data = (np.arange(MAX_N, dtype=np.uint32) % NUM_BINS).astype(np.uint8)

# Memoria en device
d_data = cuda.mem_alloc(h_data.nbytes)
d_hist = cuda.mem_alloc(NUM_BINS * np.uint32().nbytes)

cuda.memcpy_htod(d_data, h_data)

kernel_code = r"""
#define NUM_BINS 256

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

    // Acumular en histograma global
    for (int i = tid; i < NUM_BINS; i += blockDim.x) {
        unsigned int count = local_hist[i];
        if (count > 0) {
            atomicAdd(&hist[i], count);
        }
    }
}
"""

mod = SourceModule(kernel_code)
hist_global = mod.get_function("histogram_global_atomic")
hist_shared = mod.get_function("histogram_shared_atomic")

h_hist_global = np.zeros(NUM_BINS, dtype=np.uint32)
h_hist_shared = np.zeros(NUM_BINS, dtype=np.uint32)

start = cuda.Event()
stop = cuda.Event()

print("N, time_global_ms, time_shared_ms")

for exp in range(MIN_EXP, MAX_EXP + 1):
    N = 1 << exp

    # Global atomic
    cuda.memset_d32(d_hist, 0, NUM_BINS)
    start.record()
    hist_global(d_data,
                np.int32(N),
                d_hist,
                block=(THREADS, 1, 1),
                grid=(BLOCKS, 1, 1))
    stop.record()
    stop.synchronize()
    ms_global = start.time_till(stop)

    cuda.memcpy_dtoh(h_hist_global, d_hist)

    # Shared atomic
    cuda.memset_d32(d_hist, 0, NUM_BINS)
    start.record()
    hist_shared(d_data,
                np.int32(N),
                d_hist,
                block=(THREADS, 1, 1),
                grid=(BLOCKS, 1, 1))
    stop.record()
    stop.synchronize()
    ms_shared = start.time_till(stop)

    cuda.memcpy_dtoh(h_hist_shared, d_hist)

    # Verificación
    if not np.array_equal(h_hist_global, h_hist_shared):
        raise RuntimeError(f"Histogram mismatch at N={N}")

    print(f"{N}, {ms_global:.3f}, {ms_shared:.3f}")

