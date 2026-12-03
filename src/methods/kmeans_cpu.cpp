#include "kmeans_cpu.hpp"
#include <iostream>
#include "../timer.hpp"

namespace cpu {
    void init_centroids(const DataSet& data, double* centroids) {
        for (int c = 0; c < data.k; ++c) {
            for (int j = 0; j < data.d; ++j) {
                centroids[j*data.k+c] = data.points[j*data.N+c];
            }
        }
    }

    int assign_clusters(const DataSet& data, const double* centroids, int* assignments) {
        auto points_changed = 0;

        for (int i =    0; i < data.N; ++i) {
            int best_cluster = -1;
            double min_distance = std::numeric_limits<double>::max();
            for (int c = 0; c < data.k; ++c) {
                auto dist = 0.0;
                for (int j = 0; j < data.d; ++j) {
                    double diff = data.points[j * data.N + i] - centroids[j * data.k + c];
                    dist += diff * diff;
                }
                if (dist < min_distance) {
                    min_distance = dist;
                    best_cluster = c;
                }
            }
            if (best_cluster != assignments[i]) {
                assignments[i] = best_cluster;
                points_changed += 1;
            }
        }

        return points_changed;
    }

    void update_centroids(const DataSet& data, const int* assignments, double* centroids) {
        int* cluster_counts = new int[data.k]();
        double* new_centroids_sum = new double[data.k * data.d]();

        // accumulate sums of coordinates and point counts
        for (int i = 0; i < data.N; ++i) {
            int c = assignments[i];
            cluster_counts[c]++;

            for (int j = 0; j < data.d; ++j) {
                new_centroids_sum[j * data.k + c] += data.points[j * data.N + i];
            }
        }

        // calculate new position for each cluster
        for (int c = 0; c < data.k; ++c) {
            if (cluster_counts[c] > 0) {
                for (int j = 0; j < data.d; ++j) {
                    centroids[j * data.k + c] = new_centroids_sum[j * data.k + c] / cluster_counts[c];
                }
            }
        }

        delete[] cluster_counts;
        delete[] new_centroids_sum;
    }

    void run_kmeans(const DataSet& data, double* centroids, int* assignments) {
        // force all points to be marked as changed on the first iteration
        for (int i = 0; i < data.N; ++i) {
            assignments[i] = -1;
        }

        std::cout << "Initializing centroids...\n";
        init_centroids(data, centroids);

        CpuTimer timer;
        timer.start();

        constexpr int MAX_ITERATIONS = 100;

        for (int iter = 1; iter <= MAX_ITERATIONS; ++iter) {
            int changed = assign_clusters(data, centroids, assignments);

            std::cout << "Iteration " << iter << ": " << changed << " points changed cluster\n";

            // stop condition
            if (changed == 0) {
                std::cout << "Algorithm reached stop condition.\n";
                break;
            }

            update_centroids(data, assignments, centroids);
        }

        timer.stop();
        std::cout << "CPU computation time: " << timer.elapsed_ms() << " ms\n";
    }
}