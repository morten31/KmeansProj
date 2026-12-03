#pragma once
#include <string>

struct Config {
    std::string data_format;
    std::string method;
    std::string input_file;
    std::string output_file;
};

struct DataSet {
    int N;
    int d;
    int k;
    double* points; // SoA layout: points[dim * N + point_idx]
};

Config parse_arguments(int argc, char** argv);
DataSet load_data(const Config& cfg);
void write_results(const Config& cfg, const double* centroids, const int* assignments, int N, int d, int k);