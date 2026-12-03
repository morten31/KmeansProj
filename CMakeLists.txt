cmake_minimum_required(VERSION 3.20)
project(KMeans LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 23)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic")

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -Wall,-Wextra")

add_executable(KMeans
        src/main.cu
        src/io_manager.cpp
        src/methods/kmeans_cpu.cpp
        src/methods/kmeans_gpu.cu
        )

set_target_properties(KMeans PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
