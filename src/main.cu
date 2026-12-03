#include <cstdlib>
#include <exception>
#include <iostream>
#include <clocale>
#include "io_manager.hpp"
#include "methods/kmeans_cpu.hpp"
#include "methods/kmeans_gpu.cuh"
#include "timer.hpp"

int main(int argc, char** argv) {
    setlocale(LC_ALL, "C");
    // pre-initialize pointers for exception-safe cleanup
    DataSet data{0, 0, 0, nullptr};
    int32_t* assignments = nullptr;
    double* centroids = nullptr;

    try {
        Config cfg = parse_arguments(argc, argv);

        std::cout << "Loading data from file...\n";
        CpuTimer io_timer;

        io_timer.start();
        data = load_data(cfg);
        io_timer.stop();

        std::cout << "Data points: " << data.N << ", Dimensions: " << data.d
                  << ", Clusters: " << data.k << "\n";
        std::cout << "Loading time: " << io_timer.elapsed_ms() << " ms\n";
        std::cout << "Algorithm method: " << cfg.method << "\n";

        // memory allocation for results
        assignments = new int32_t[data.N]();
        centroids = new double[data.k * data.d]();

        std::cout << "Computations started...\n";
        if (cfg.method == "cpu") {
            cpu::run_kmeans(data, centroids, assignments);
        } else if (cfg.method == "gpu1" or cfg.method == "gpu2"){
            gpu::run_kmeans_gpu_template(data, centroids, assignments, cfg.method);
        }

        std::cout << "Writing results..\n";
        io_timer.start();
        write_results(cfg, centroids, assignments, data.N, data.d, data.k);
        io_timer.stop();
        std::cout << "Writing time: " << io_timer.elapsed_ms() << " ms\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        // release host memory on error (GPU memory is freed inside run_kmeans_gpu)
        delete[] data.points;
        delete[] assignments;
        delete[] centroids;
        return EXIT_FAILURE;
    }
    delete[] data.points;
    delete[] assignments;
    delete[] centroids;
    return EXIT_SUCCESS;
}