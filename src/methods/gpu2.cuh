#pragma once

#define MAX_DIM 20
#define MAX_CENTROIDS 20

namespace gpu {
    // phase 1: computes per-block partial sums and counts using warp shuffles
    template <int D>
    __global__ __launch_bounds__(256) void partial_reduce_gpu2(const double* points, const int* assignments, double* block_sums, int* block_counts, int N, int k, int blocks_N) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = gridDim.x * blockDim.x;
        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        unsigned int mask = 0xffffffff;

        __shared__ int warp_counts[8];
        __shared__ double warp_sums[8][D];

        // outer loop over cluster count allows for reduced register usage
        for (int c = 0; c < k; ++c) {
            int local_count = 0;
            double local_sums[D] = {0.0};

            for (int i = idx; i < N; i += stride) {
                if (assignments[i] == c) {
                    local_count++;
                    for (int j = 0; j < D; ++j) {
                        local_sums[j] += points[j * N + i];
                    }
                }
            }

            // reduction in single warp
            for (int offset = 16; offset > 0; offset /= 2) {
                local_count += __shfl_down_sync(mask, local_count, offset);
                for (int j = 0; j < D; ++j) {
                    local_sums[j] += __shfl_down_sync(mask, local_sums[j], offset);
                }
            }

            // first thread in warp writes to shared memory
            if (lane_id == 0) {
                warp_counts[warp_id] = local_count;
                for (int j = 0; j < D; ++j) {
                    warp_sums[warp_id][j] = local_sums[j];
                }
            }
            __syncthreads();

            // first warp reduces sums from shared memory
            if (warp_id == 0) {
                int block_count = (lane_id < 8) ? warp_counts[lane_id] : 0;
                double block_sums_j[D];
                for (int j = 0; j < D; ++j) {
                    block_sums_j[j] = (lane_id < 8) ? warp_sums[lane_id][j] : 0.0;
                }

                for (int offset = 4; offset > 0; offset /= 2) {
                    block_count += __shfl_down_sync(mask, block_count, offset);
                    for (int j = 0; j < D; ++j) {
                        block_sums_j[j] += __shfl_down_sync(mask, block_sums_j[j], offset);
                    }
                }

                // first thread saves calculated sum to global memory
                if (lane_id == 0) {
                    block_counts[c * blocks_N + blockIdx.x] = block_count;
                    for (int j = 0; j < D; ++j) {
                        block_sums[j * (k * blocks_N) + c * blocks_N + blockIdx.x] = block_sums_j[j];
                    }
                }
            }
            __syncthreads();
        }
    }

    // phase 2: merges per-block partial results into final centroids (1 block per cluster)
    template <int D>
    __global__ void merge_partials_gpu2(double* centroids, const double* block_sums, const int* block_counts, int k, int blocks_N) {
        int c = blockIdx.x; // 1 block per cluster
        int tid = threadIdx.x;
        int warp_id = tid / 32;
        int lane_id = tid % 32;
        unsigned int mask = 0xffffffff;

        int total_count = 0;
        double total_sums[D] = {0.0};

        __shared__ int warp_counts[8];
        __shared__ double warp_sums[8][D];

        // each thread accumulates a subset of block partials
        for (int b = tid; b < blocks_N; b += blockDim.x) {
            total_count += block_counts[c * blocks_N + b];
            for (int j = 0; j < D; ++j) {
                total_sums[j] += block_sums[j * (k * blocks_N) + c * blocks_N + b];
            }
        }

        // reduction in single warp
        for (int offset = 16; offset > 0; offset /= 2) {
            total_count += __shfl_down_sync(mask, total_count, offset);
            for (int j = 0; j < D; ++j) {
                total_sums[j] += __shfl_down_sync(mask, total_sums[j], offset);
            }
        }

        // first thread in warp writes to shared memory
        if (lane_id == 0) {
            warp_counts[warp_id] = total_count;
            for (int j = 0; j < D; ++j) {
                warp_sums[warp_id][j] = total_sums[j];
            }
        }
        __syncthreads();

        // first warp reduces sums from shared memory
        if (warp_id == 0) {
            int final_count = (lane_id < 8) ? warp_counts[lane_id] : 0;
            double final_sums[D];
            for (int j = 0; j < D; ++j) {
                final_sums[j] = (lane_id < 8) ? warp_sums[lane_id][j] : 0.0;
            }

            for (int offset = 4; offset > 0; offset /= 2) {
                final_count += __shfl_down_sync(mask, final_count, offset);
                for (int j = 0; j < D; ++j) {
                    final_sums[j] += __shfl_down_sync(mask, final_sums[j], offset);
                }
            }

            // division of the centroid sum
            if (lane_id == 0 && final_count > 0) {
                for (int j = 0; j < D; ++j) {
                    centroids[j * k + c] = final_sums[j] / final_count;
                }
            }
        }
    }
}