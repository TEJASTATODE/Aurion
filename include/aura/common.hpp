#pragma once

#include <cstddef>
#include <cstdint>

namespace aura {

// User-supplied id.
using VectorId = std::uint64_t;

// Dense row index. 32 bits halves graph link memory and allows ~4 billion vectors.
using InternalId = std::uint32_t;

enum class Metric : std::uint8_t {
    L2,  // squared Euclidean distance
    InnerProduct,
    Cosine  // vectors are normalized on insert
};

// Smaller distance = more similar, for every metric:
//   L2: squared distance, InnerProduct: -dot(q, v), Cosine: 1 - cos(q, v)
struct SearchResult {
    VectorId id;
    float distance;
};

// One cache line.
inline constexpr std::size_t kAlignment = 64;

// Rows are zero-padded to a multiple of 16 floats so SIMD loops have no tail.
inline constexpr std::size_t kDimPadding = 16;

constexpr std::size_t padded_dim(std::size_t dim) noexcept {
    return (dim + kDimPadding - 1) / kDimPadding * kDimPadding;
}

}  // namespace aura
