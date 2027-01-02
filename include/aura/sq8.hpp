#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// 8-bit scalar quantization with a per-dimension range:
//
//   code = round((x - min[d]) / scale[d]),  scale[d] = (max[d] - min[d]) / 255
//
// Distances are asymmetric: float query against quantized rows.
using Sq8DotFn = float (*)(const float*, const std::uint8_t*, std::size_t) noexcept;
using Sq8L2Fn = float (*)(const float*, const float*, const std::uint8_t*, std::size_t) noexcept;

// Query terms precomputed once per search.
struct Sq8Query {
    std::vector<float> a;  // L2: q - min; dot and cosine: q * scale
    const float* scale = nullptr;
    float bias = 0.0f;  // dot and cosine: dot(q, min)
    Metric metric = Metric::L2;
    std::size_t pdim = 0;
    Sq8L2Fn l2 = nullptr;
    Sq8DotFn dot = nullptr;

    float distance(const std::uint8_t* code) const noexcept {
        switch (metric) {
            case Metric::L2:
                return l2(a.data(), scale, code, pdim);
            case Metric::InnerProduct:
                return -(bias + dot(a.data(), code, pdim));
            case Metric::Cosine:
                return 1.0f - (bias + dot(a.data(), code, pdim));
        }
        return 0.0f;
    }
};

class Sq8Quantizer {
public:
    Sq8Quantizer() = default;
    // Padding dimensions must have min = scale = 0.
    Sq8Quantizer(std::vector<float> min, std::vector<float> scale);

    // rows are stride floats apart; only the first dim of each are used.
    static Sq8Quantizer train(const float* rows, std::size_t n, std::size_t stride,
                              std::size_t dim, std::size_t pdim);

    // Values outside the trained range are clamped.
    void encode(const float* row, std::uint8_t* code) const noexcept;
    void decode(const std::uint8_t* code, float* row) const noexcept;

    // query must be padded, and normalized for cosine.
    Sq8Query prepare(const float* query, Metric metric) const;

    std::size_t padded_dim() const noexcept { return min_.size(); }
    const std::vector<float>& min() const noexcept { return min_; }
    const std::vector<float>& scale() const noexcept { return scale_; }

private:
    std::vector<float> min_;
    std::vector<float> scale_;
};

namespace sq8 {
namespace scalar {
// sum((qm[i] - code[i] * scale[i])^2), qm = q - min
float l2(const float* qm, const float* scale, const std::uint8_t* code, std::size_t n) noexcept;
// sum(qs[i] * code[i]), qs = q * scale
float dot(const float* qs, const std::uint8_t* code, std::size_t n) noexcept;
}  // namespace scalar
namespace avx2 {
// Require aura::avx2::supported().
float l2(const float* qm, const float* scale, const std::uint8_t* code, std::size_t n) noexcept;
float dot(const float* qs, const std::uint8_t* code, std::size_t n) noexcept;
}  // namespace avx2
}  // namespace sq8

}  // namespace aura
