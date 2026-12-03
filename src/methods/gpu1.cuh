#pragma once

#define MAX_DIM 20
#define MAX_CENTROIDS 20

namespace gpu {

    // accumulates point coordinates and counts per cluster using shared memory atomics
    template <int D>
    __global__ __launch_bounds__(256) void accumulate_gpu1(const double* points, const int * assignments, double* global_sums, int* global_counts, int N, int k) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = gridDim.x * blockDim.x;
        int tid = threadIdx.x;

        // block-local accumulators in shared memory
        __shared__ int sh_counts[MAX_CENTROIDS];
        if (tid < k) {
            sh_counts[tid] = 0;
        }

        __shared__ double sh_sums[(MAX_CENTROIDS)*D];
        for (int i = tid; i < k * D; i += blockDim.x) {
            sh_sums[i] = 0.0;
        }

        __syncthreads();

        // accumulate locally to reduce global atomic contention
        for (int i = idx; i < N; i += stride) {
            int c = assignments[i];

            atomicAdd(&sh_counts[c], 1);

            for (int j = 0; j < D; ++j) {
                atomicAdd(&sh_sums[j * k + c], points[j * N + i]);
            }
        }
        __syncthreads();

        // flush block results to global memory
        if (tid < k and sh_counts[tid] > 0) {
            atomicAdd(&global_counts[tid], sh_counts[tid]);
        }
        for (int i = tid; i < k * D; i += blockDim.x) {
            if (sh_sums[i] != 0.0) {
                atomicAdd(&global_sums[i], sh_sums[i]);
            }
        }
    }

    // computes new centroids by dividing global sums by cluster counts
    template <int D>
    __global__ void average_gpu1(double* centroids, const double* global_sums, const int* global_counts, int k) {
        int tid = threadIdx.x;

        if (tid < k * D) {
            // map thread index to cluster c and dimension j
            int c = tid % k;
            int j = tid / k;

            int count = global_counts[c];
            if (count > 0) {
                centroids[j * k + c] = global_sums[tid] / count;
            }
        }
    }
}
