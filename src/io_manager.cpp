#include "io_manager.hpp"

#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <iostream>

Config parse_arguments(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: KMeans data_format computation_method input_file output_file\n";
        std::exit(EXIT_FAILURE);
    }

    Config cfg;
    cfg.data_format = argv[1];
    cfg.method = argv[2];
    cfg.input_file = argv[3];
    cfg.output_file = argv[4];

    if (cfg.data_format != "txt" && cfg.data_format != "bin") {
        std::cerr << "Error: data_format must be 'txt' or 'bin'\n";
        std::exit(EXIT_FAILURE);
    }

    if (cfg.method != "gpu1" && cfg.method != "gpu2" && cfg.method != "cpu") {
        std::cerr << "Error: computation_method must be 'gpu1', 'gpu2', or 'cpu'\n";
        std::exit(EXIT_FAILURE);
    }

    return cfg;
}

DataSet load_data(const Config& cfg) {
    DataSet data{0, 0, 0, nullptr};
    FILE* file = nullptr;

    auto validate_parameters = [](int N, int d, int k) {
        if (d < 1 || d > 20) throw std::runtime_error("Error: Dimension (d) must be between 1 and 20.");
        if (k < 2 || k > 20) throw std::runtime_error("Error: Clusters (k) must be between 2 and 20.");
        if (N <= 0) throw std::runtime_error("Error: Number of points (N) must be greater than 0.");
    };

    if (cfg.data_format == "txt") {
        file = std::fopen(cfg.input_file.c_str(), "r");
        if (!file) {
            throw std::runtime_error("Error: Failed to open input txt file.");
        }

        std::fscanf(file, "%d %d %d", &data.N, &data.d, &data.k);
        validate_parameters(data.N, data.d, data.k);

        data.points = new double[data.N * data.d];

        for (int i = 0; i < data.N; ++i) {
            for (int j = 0; j < data.d; ++j) {
                double val;
                std::fscanf(file, "%lf", &val);
                data.points[j * data.N + i] = val; // store in SoA layout
            }
        }
    } else {
        file = std::fopen(cfg.input_file.c_str(), "rb");
        if (!file) {
            throw std::runtime_error("Error: Failed to open input binary file.");
        }

        std::fread(&data.N, sizeof(int32_t), 1, file);
        std::fread(&data.d, sizeof(int32_t), 1, file);
        std::fread(&data.k, sizeof(int32_t), 1, file);

        data.points = new double[data.N * data.d];
        auto point_buffer = new double[data.d]; // temporary buffer for reading one AoS point

        for (int i = 0; i < data.N; ++i) {
            std::fread(point_buffer, sizeof(double), data.d, file);
            for (int j = 0; j < data.d; ++j) {
                data.points[j * data.N + i] = point_buffer[j]; // transpose to SoA
            }
        }
        delete[] point_buffer;
    }

    std::fclose(file);
    return data;
}

void write_results(const Config& cfg, const double* centroids, const int* assignments, int N, int d, int k) {
    FILE* file = std::fopen(cfg.output_file.c_str(), "w");
    if (!file) {
        throw std::runtime_error("Error: Failed to open output file for writing.");
    }

    for (int c = 0; c < k; ++c) {
        for (int j = 0; j < d; ++j) {
            std::fprintf(file, "%f", centroids[j * k + c]);
            if (j < d - 1) {
                std::fprintf(file, " ");
            }
        }
        std::fprintf(file, "\n");
    }

    for (int i = 0; i < N; ++i) {
        std::fprintf(file, "%d\n", assignments[i]);
    }

    std::fclose(file);
}