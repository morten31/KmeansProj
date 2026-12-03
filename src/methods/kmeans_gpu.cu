#include <array>
#include <cuda/std/limits>
#include <iostream>
#include <utility>
#include "../timer.hpp"
#include "gpu1.cuh"
#include "gpu2.cuh"
#include "kmeans_gpu.cuh"


#define MAX_CENTROIDS 20
#define MAX_DIM 20

// constant memory for assigning points to clusters
__constant__ double c_centroids[MAX_CENTROIDS*MAX_DIM];

namespace gpu {
    template <int D>
    __global__ void init_centroids_kernel(const double* points, double* centroids, int N, int k) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;

        if (c < k) {
            for (int j = 0; j < D; ++j) {
                centroids[j * k + c] = points[j * N + c];
            }
        }
    }

    template <int D>
    __global__ void assign_clusters_kernel(const double* points, int* assignments, int* global_changes, int N, int k) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = gridDim.x * blockDim.x;
        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;

        // count of  changes in this thread
        int local_changes = 0;

        // count of changes in this warp
        __shared__ int warp_changes[8];

        // for each point find its closest centroid
        for (int i = idx; i < N; i += stride) {
            double pt[D]; // point dimensions are saved in registers
            for (int j = 0; j < D; ++j) {
                pt[j] = points[j * N + i];
            }

            double min_dist = cuda::std::numeric_limits<double>::max();
            int best_k = -1;

            for (int c = 0; c < k; ++c) {
                double dist = 0.0;
                for (int j = 0; j < D; ++j) {
                    double diff = pt[j] - c_centroids[j * k + c];
                    dist = fma(diff, diff, dist);
                }
                if (dist < min_dist) {
                    min_dist = dist;
                    best_k = c;
                }
            }
            if (assignments[i] != best_k) {
                assignments[i] = best_k;
                local_changes++;
            }
        }

        // sum up number of changes in this warp
        unsigned int mask = 0xffffffff;
        for (int offset = 16; offset > 0; offset /= 2) {
            local_changes += __shfl_down_sync(mask, local_changes, offset);
        }

        if (lane_id == 0) {
            warp_changes[warp_id] = local_changes;
        }
        __syncthreads();

        // sum up number of changes of all warps in block
        if (warp_id == 0) {
            int warp_sum = (lane_id < 8) ? warp_changes[lane_id] : 0;

            for (int offset = 4; offset > 0; offset /= 2) {
                warp_sum += __shfl_down_sync(mask, warp_sum, offset);
            }

            // one thread adds block sum to global sum
            if (lane_id == 0 && warp_sum > 0) {
                atomicAdd(global_changes, warp_sum);
            }
        }
    }

    template <int D>
    void run_kmeans_gpu(const DataSet& data, double* h_centroids, int* h_assignments, const std::string_view method) {
        GpuTimer timer;
        // common memory
        double *d_points = nullptr, *d_centroids = nullptr;
        int *d_assignments = nullptr, *d_global_changes = nullptr;

        // memory for gpu1
        double* d_global_sums = nullptr;
        int* d_global_counts = nullptr;

        // memory for gpu2
        double* d_block_sums = nullptr;
        int* d_block_counts = nullptr;

        // lambda function for cleaning up memory
        auto cleanup_device = [&]() {
            auto safe_free = [](void* ptr) {
                if (ptr != nullptr) {
                    cudaError_t err = cudaFree(ptr);
                    if (err != cudaSuccess) {
                        std::cerr << "CUDA Error during cleanup: " << cudaGetErrorString(err) << "\n";
                    }
                }
            };
            safe_free(d_points); d_points = nullptr;
            safe_free(d_centroids); d_centroids = nullptr;
            safe_free(d_assignments); d_assignments = nullptr;
            safe_free(d_global_changes); d_global_changes = nullptr;
            safe_free(d_global_sums); d_global_sums = nullptr;
            safe_free(d_global_counts); d_global_counts = nullptr;
            safe_free(d_block_sums); d_block_sums = nullptr;
            safe_free(d_block_counts); d_block_counts = nullptr;
        };

        try {
            GpuTimer timer;

            CUDA_CHECK(cudaMalloc(&d_points, data.N * data.d * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_centroids, data.k * data.d * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_assignments, data.N * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_global_changes, sizeof(int)));

            timer.start();
            CUDA_CHECK(cudaMemcpy(d_points, data.points, data.N * data.d * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_assignments, -1, data.N * sizeof(int)));
            timer.stop();
            std::cout << "CPU->GPU transfer time: " << timer.elapsed_ms() << " ms\n";

            init_centroids_kernel<D><<<1, data.k>>>(d_points, d_centroids, data.N, data.k);
            CUDA_CHECK_KERNEL();

            constexpr int THREADS_PER_BLOCK = 256;
            int deviceId;
            CUDA_CHECK(cudaGetDevice(&deviceId));
            cudaDeviceProp props{};
            CUDA_CHECK(cudaGetDeviceProperties(&props, deviceId));
            int max_needed_blocks = (data.N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;


            // calculate block count for phase 1 - assigning
            int maxBlocksForAssign;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &maxBlocksForAssign,
                assign_clusters_kernel<D>,
                THREADS_PER_BLOCK,
                0
                ));
            int blocks_assign = props.multiProcessorCount * maxBlocksForAssign;
            if (blocks_assign > max_needed_blocks) {
                blocks_assign = max_needed_blocks;
            }

            // calculate block count for phase 2, gpu2 - calculating new centroids
            int maxBlocksReduce;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &maxBlocksReduce,
                partial_reduce_gpu2<D>,
                THREADS_PER_BLOCK,
                0
                ));
            int blocks_reduce = props.multiProcessorCount * maxBlocksReduce;
            if (blocks_reduce > max_needed_blocks) blocks_reduce = max_needed_blocks;

            // allocate method specific memory
            if (method == "gpu1") {
                CUDA_CHECK(cudaMalloc(&d_global_sums, data.k * data.d * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&d_global_counts, data.k * sizeof(int)));
            } else if (method == "gpu2") {
                CUDA_CHECK(cudaMalloc(&d_block_sums, blocks_reduce * data.k * data.d * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&d_block_counts, blocks_reduce * data.k * sizeof(int)));
            }

            constexpr int MAX_ITERATIONS = 100;
            timer.start();
            for (int iter = 1; iter <= MAX_ITERATIONS; ++iter) {
                // update constant memory
                CUDA_CHECK(cudaMemcpyToSymbol(c_centroids, d_centroids, data.k * D * sizeof(double), 0, cudaMemcpyDeviceToDevice));

                int h_changes = 0;
                CUDA_CHECK(cudaMemcpy(d_global_changes, &h_changes, sizeof(int), cudaMemcpyHostToDevice));

                assign_clusters_kernel<D><<<blocks_assign, THREADS_PER_BLOCK>>>(d_points, d_assignments, d_global_changes, data.N, data.k);
                CUDA_CHECK_KERNEL();

                CUDA_CHECK(cudaMemcpy(&h_changes, d_global_changes, sizeof(int), cudaMemcpyDeviceToHost));
                std::cout << "Iteration " << iter << ": " << h_changes << " points changed cluster\n";

                if (h_changes == 0) {
                    std::cout << "Algorithm reached stop condition.\n";
                    break;
                }

                if (method == "gpu1") {
                    CUDA_CHECK(cudaMemset(d_global_counts, 0, data.k * sizeof(int)));
                    CUDA_CHECK(cudaMemset(d_global_sums, 0, data.k * D * sizeof(double)));

                    accumulate_gpu1<D><<<blocks_assign, THREADS_PER_BLOCK>>>(d_points, d_assignments, d_global_sums, d_global_counts, data.N, data.k);
                    CUDA_CHECK_KERNEL();
                    average_gpu1<D><<<1, data.k * D>>>(d_centroids, d_global_sums, d_global_counts, data.k);
                    CUDA_CHECK_KERNEL();
                } else if (method == "gpu2") {
                    CUDA_CHECK(cudaMemset(d_block_counts, 0, blocks_reduce * data.k * sizeof(int)));
                    CUDA_CHECK(cudaMemset(d_block_sums, 0, blocks_reduce * data.k * D * sizeof(double)));

                    partial_reduce_gpu2<D><<<blocks_reduce, THREADS_PER_BLOCK>>>(d_points, d_assignments, d_block_sums, d_block_counts, data.N, data.k, blocks_reduce);
                    CUDA_CHECK_KERNEL();
                    merge_partials_gpu2<D><<<data.k, THREADS_PER_BLOCK>>>(d_centroids, d_block_sums, d_block_counts, data.k, blocks_reduce);
                    CUDA_CHECK_KERNEL();
                }
            }
            timer.stop();
            std::cout << "GPU computation time (" << method << "): " << timer.elapsed_ms() << " ms\n";

            timer.start();
            CUDA_CHECK(cudaMemcpy(h_assignments, d_assignments, data.N * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_centroids, d_centroids, data.k * data.d * sizeof(double), cudaMemcpyDeviceToHost));
            timer.stop();
            std::cout << "GPU->CPU transfer time: " << timer.elapsed_ms() << " ms\n";

            CUDA_CHECK(cudaFree(d_points));
            CUDA_CHECK(cudaFree(d_centroids));
            CUDA_CHECK(cudaFree(d_assignments));
            CUDA_CHECK(cudaFree(d_global_changes));

            if (method == "gpu1") {
                CUDA_CHECK(cudaFree(d_global_sums));
                CUDA_CHECK(cudaFree(d_global_counts));
            } else if (method == "gpu2") {
                CUDA_CHECK(cudaFree(d_block_sums));
                CUDA_CHECK(cudaFree(d_block_counts));
            }
        } catch (...) {
            cleanup_device();
            throw;
        }
    }

    // pointer to main kmeans function
    using KmeansFuncPtr = void(*)(const DataSet&, double*, int*, std::string_view);

    // creates array of function pointers
    template <std::size_t... Is>
    constexpr auto make_dispatcher_table(std::index_sequence<Is...>) {
        return std::array<KmeansFuncPtr, sizeof...(Is)>{
            &run_kmeans_gpu<Is + 1>...
        };
    }

    void run_kmeans_gpu_template(const DataSet& data, double* h_centroids, int* h_assignments, const std::string_view method) {
        // table of 20 generated function pointers
        static constexpr auto dispatcher = make_dispatcher_table(std::make_index_sequence<20>{});

        // uses appropriate function directly
        dispatcher[data.d - 1](data, h_centroids, h_assignments, method);
    }
}
