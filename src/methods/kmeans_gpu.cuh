#pragma once
#include <cstdlib>
#include <string_view>
#include "../io_manager.hpp"

// wrapper for each cuda API function to check for errors
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            throw std::runtime_error(cudaGetErrorString(err)); \
        } \
    } while (0)

// checks kernel for any initialization errors and execution errors
#define CUDA_CHECK_KERNEL() \
    do { \
        CUDA_CHECK(cudaGetLastError()); \
        CUDA_CHECK(cudaDeviceSynchronize()); \
    } while (0)


namespace gpu {
    // initializes centroids with first k points
    template <int D>
    __global__ void init_centroids_kernel(const double* points,  double* centroids, int N, int k);

    // assigns closest centroid to each point, saves number of changes to global_changes
    template <int D>
    __global__ void assign_clusters_kernel(const double* points, int* assignments, int* global_changes, int N, int k);

    // main function running gpu logic. manages memory, handles errors,
    template <int D>
    void run_kmeans_gpu(const DataSet& data, double* h_centroids, int* h_assignments, const std::string_view method);

    // wrapper function that creates versions of run_kmeans_gpu for each dimension 1 to 20
    void run_kmeans_gpu_template(const DataSet& data, double* h_centroids, int* h_assignments, const std::string_view method);
}


