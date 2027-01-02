#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "aura/common.hpp"
#include "aura/thread_pool.hpp"
#include "aura/vector_store.hpp"

namespace aura {

// Exact nearest-neighbour search by full scan. Used as ground truth for HNSW.
class FlatIndex {
public:
    FlatIndex(std::size_t dim, Metric metric);

    void add(VectorId id, std::span<const float> vec);
    void reserve(std::size_t n) { store_.reserve(n); }

    // Up to k results, best first. Throws on a wrong query dimension.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k) const;

    // queries holds num_queries vectors back to back.
    // Concurrent searches are safe; add() must not run at the same time.
    std::vector<std::vector<SearchResult>> search_batch(std::span<const float> queries,
                                                        std::size_t num_queries, std::size_t k,
                                                        ThreadPool& pool) const;

    std::size_t size() const noexcept { return store_.size(); }
    std::size_t dim() const noexcept { return store_.dim(); }
    Metric metric() const noexcept { return store_.metric(); }
    std::size_t memory_bytes() const noexcept { return store_.memory_bytes(); }

private:
    VectorStore store_;
};

}  // namespace aura
