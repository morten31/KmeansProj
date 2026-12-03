#pragma once
#include <chrono>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include "methods/kmeans_gpu.cuh"
#endif

class CpuTimer {
public:
    void start() {
        start_time = std::chrono::high_resolution_clock::now();
    }

    void stop() {
        end_time = std::chrono::high_resolution_clock::now();
    }

    double elapsed_ms() const {
        std::chrono::duration<double, std::milli> elapsed = end_time - start_time;
        return elapsed.count();
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start_time;
    std::chrono::time_point<std::chrono::high_resolution_clock> end_time;
};

#ifdef __CUDACC__
class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_event));
        cudaError_t err = cudaEventCreate(&stop_event);
        if (err != cudaSuccess) {
            // clean up start_event manually if second creation fails
            cudaEventDestroy(start_event);
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";
            throw std::runtime_error(cudaGetErrorString(err));
        }
    }

    ~GpuTimer() {
        // do not throw from destructor; log any cleanup errors instead
        if (start_event) {
            cudaError_t err = cudaEventDestroy(start_event);
            if (err != cudaSuccess) {
                std::cerr << "CUDA Error: " << cudaGetErrorString(err)
                          << " at " << __FILE__ << ":" << __LINE__ << "\n";
            }
        }
        if (stop_event) {
            cudaError_t err = cudaEventDestroy(stop_event);
            if (err != cudaSuccess) {
                std::cerr << "CUDA Error: " << cudaGetErrorString(err)
                          << " at " << __FILE__ << ":" << __LINE__ << "\n";
            }
        }
    }

    void start() {
        CUDA_CHECK(cudaEventRecord(start_event, 0));
    }

    void stop() {
        CUDA_CHECK(cudaEventRecord(stop_event, 0));
        // wait for stop_event before elapsed_ms() can be queried
        CUDA_CHECK(cudaEventSynchronize(stop_event));
    }

    float elapsed_ms() const {
        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_event, stop_event));
        return milliseconds;
    }

private:
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
};
#endif