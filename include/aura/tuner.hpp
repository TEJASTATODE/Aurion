#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "aura/hnsw_index.hpp"

namespace aura {

// Measured recall of one index at increasing ef.
struct RecallCurve {
    std::vector<std::pair<std::size_t, double>> points;  // (ef, recall), ef increasing
    bool from_real_queries = false;

    // Smallest ef that reaches target, or the largest measured one.
    std::size_t ef_for(double target) const;
    // Recall measured at ef_for(target); 0 if empty.
    double recall_for(double target) const;
};

// Uses sampled stored vectors as queries, excluding each from its own results.
// Ground truth is an exact scan per sample.
RecallCurve measure_recall_curve(const HnswIndex& index, std::size_t k = 10,
                                 std::size_t samples = 50, std::uint64_t seed = 7);

// Uses real queries: count vectors stored back to back. Stored vectors can
// overestimate recall when queries are distributed differently.
RecallCurve measure_recall_curve_with(const HnswIndex& index, std::span<const float> queries,
                                      std::size_t count, std::size_t k = 10);

}  // namespace aura
