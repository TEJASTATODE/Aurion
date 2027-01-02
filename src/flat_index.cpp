#include "aura/flat_index.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "aura/distance.hpp"
#include "aura/topk.hpp"

namespace aura {

FlatIndex::FlatIndex(std::size_t dim, Metric metric) : store_(dim, metric) {}

void FlatIndex::add(VectorId id, std::span<const float> vec) { store_.add(id, vec); }

std::vector<SearchResult> FlatIndex::search(std::span<const float> query, std::size_t k) const {
    const std::size_t dim = store_.dim();
    if (query.size() != dim) {
        throw std::invalid_argument("FlatIndex: expected query dimension " + std::to_string(dim) +
                                    ", got " + std::to_string(query.size()));
    }

    std::vector<float> q(store_.padded_dim(), 0.0f);
    std::copy(query.begin(), query.end(), q.begin());
    if (store_.metric() == Metric::Cosine) {
        normalize(q.data(), dim);
    }

    TopK top(std::min(k, store_.size()));
    const std::size_t n = store_.size();

    const DistanceKernels& kernels = distance_kernels();
    const std::size_t pdim = store_.padded_dim();
    const float* qp = q.data();

    switch (store_.metric()) {
        case Metric::L2: {
            const DistanceFn l2 = kernels.l2_squared;
            for (std::size_t i = 0; i < n; ++i) {
                const auto id = static_cast<InternalId>(i);
                top.push(store_.id_at(id), l2(qp, store_.row(id), pdim));
            }
            break;
        }
        case Metric::InnerProduct: {
            const DistanceFn ip = kernels.inner_product;
            for (std::size_t i = 0; i < n; ++i) {
                const auto id = static_cast<InternalId>(i);
                top.push(store_.id_at(id), -ip(qp, store_.row(id), pdim));
            }
            break;
        }
        case Metric::Cosine: {
            const DistanceFn ip = kernels.inner_product;
            for (std::size_t i = 0; i < n; ++i) {
                const auto id = static_cast<InternalId>(i);
                top.push(store_.id_at(id), 1.0f - ip(qp, store_.row(id), pdim));
            }
            break;
        }
    }
    return top.take_sorted();
}
std::vector<std::vector<SearchResult>> FlatIndex::search_batch(std::span<const float> queries,
                                                               std::size_t num_queries,
                                                               std::size_t k,
                                                               ThreadPool& pool) const {
    const std::size_t dim = store_.dim();
    if (queries.size() != num_queries * dim) {
        throw std::invalid_argument("FlatIndex: search_batch expected " +
                                    std::to_string(num_queries * dim) + " floats, got " +
                                    std::to_string(queries.size()));
    }
    // Each task writes only its own slot, so no locking is needed.
    std::vector<std::vector<SearchResult>> results(num_queries);
    pool.parallel_for(num_queries, [&](std::size_t begin, std::size_t end) {
        for (std::size_t q = begin; q < end; ++q) {
            results[q] = search(queries.subspan(q * dim, dim), k);
        }
    });
    return results;
}

}  // namespace aura
