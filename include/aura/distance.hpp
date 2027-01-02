#pragma once

#include <cstddef>

namespace aura {

// These use the fastest kernels the CPU supports.

float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;

float inner_product(const float* a, const float* b, std::size_t dim) noexcept;

// Scales v to unit length in place. A zero vector is left unchanged.
void normalize(float* v, std::size_t dim) noexcept;

// Function pointers for hot loops, so the kernel is selected only once.
using DistanceFn = float (*)(const float*, const float*, std::size_t) noexcept;

struct DistanceKernels {
    DistanceFn l2_squared;
    DistanceFn inner_product;
    const char* name;  // "avx2" or "scalar"
};

// Selected once, at first use.
const DistanceKernels& distance_kernels() noexcept;

namespace scalar {
float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;
float inner_product(const float* a, const float* b, std::size_t dim) noexcept;
}  // namespace scalar

namespace avx2 {
// True if the CPU supports AVX2 and FMA.
bool supported() noexcept;
// Require supported().
float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;
float inner_product(const float* a, const float* b, std::size_t dim) noexcept;
}  // namespace avx2

}  // namespace aura
