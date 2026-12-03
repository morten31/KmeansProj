#pragma once
#include "../io_manager.hpp"

namespace cpu {
    // initializes centroids with first k points
    void init_centroids(const DataSet& data, double* centroids);

    // assigns closest centroid to each point, returns number of points with changes
    // does so iteratively
    int assign_clusters(const DataSet& data, const double* centroids, int* assignments);

    // updates centroids iteratively
    void update_centroids(const DataSet& data, const int* assignments, double* centroids);

    // main function managing algorithm steps, time and changes.
    void run_kmeans(const DataSet& data, double* centroids, int* assignments);
}