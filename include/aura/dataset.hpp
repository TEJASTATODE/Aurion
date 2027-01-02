#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// Row-major block of vectors.
template <typename T>
struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<T> data;

    std::span<const T> row(std::size_t i) const {
        return {data.data() + i * cols, cols};
    }
};

// Readers for the .fvecs / .ivecs ANN benchmark formats: each record is an
// int32 dimension followed by that many float32 / int32 values.
// Throw std::runtime_error on a missing or malformed file.
Matrix<float> load_fvecs(const std::string& path,
                         std::size_t max_rows = std::numeric_limits<std::size_t>::max());
Matrix<std::int32_t> load_ivecs(const std::string& path,
                                std::size_t max_rows = std::numeric_limits<std::size_t>::max());

void save_fvecs(const std::string& path, const Matrix<float>& m);

// Fraction of the true k nearest neighbours found. truth is ordered best first.
double recall_at_k(std::span<const SearchResult> got, std::span<const std::int32_t> truth,
                   std::size_t k);
// Like recall_at_k(), but a result tied with the k-th true distance counts as a hit.
double recall_at_k_with_ties(std::span<const SearchResult> got, float true_kth_distance,
                             std::size_t k);
}  // namespace aura
