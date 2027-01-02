#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// All vectors of an index in one contiguous, 64-byte-aligned block.
// Row i starts at i * padded_dim(); padding is zero. Cosine rows are normalized
// on insert. Not thread-safe.
class VectorStore {
public:
    VectorStore(std::size_t dim, Metric metric);

    VectorStore(const VectorStore&) = delete;
    VectorStore& operator=(const VectorStore&) = delete;
    VectorStore(VectorStore&&) noexcept = default;
    VectorStore& operator=(VectorStore&&) noexcept = default;
    ~VectorStore() = default;

    // Throws std::invalid_argument on a wrong size or duplicate id, leaving the
    // store unchanged.
    InternalId add(VectorId id, std::span<const float> vec);

    void reserve(std::size_t n);

    std::optional<InternalId> find(VectorId id) const;

    // Uses rows in place (e.g. from a mapped file) instead of copying them.
    // The store must be empty and rows must outlive it. The first add() copies
    // everything into owned memory.
    void attach_external(const float* rows, std::span<const VectorId> ids);
    bool is_external() const noexcept { return external_ != nullptr; }

    const float* row(InternalId i) const noexcept { return base() + std::size_t{i} * pdim_; }
    VectorId id_at(InternalId i) const noexcept { return ids_[i]; }

    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t dim() const noexcept { return dim_; }
    std::size_t padded_dim() const noexcept { return pdim_; }
    Metric metric() const noexcept { return metric_; }

    // Approximate heap usage. Mapped rows are not counted.
    std::size_t memory_bytes() const noexcept;

private:
    struct AlignedDelete {
        void operator()(float* p) const noexcept {
            ::operator delete[](p, std::align_val_t{kAlignment});
        }
    };
    using Buffer = std::unique_ptr<float[], AlignedDelete>;

    static Buffer allocate(std::size_t floats);
    const float* base() const noexcept { return external_ != nullptr ? external_ : data_.get(); }
    void grow_to(std::size_t new_capacity);

    std::size_t dim_;
    std::size_t pdim_;
    Metric metric_;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
    Buffer data_;
    const float* external_ = nullptr;  // set by attach_external()
    std::vector<VectorId> ids_;                              // internal -> user id
    std::unordered_map<VectorId, InternalId> id_to_internal_; // user id -> internal
};

}  // namespace aura
