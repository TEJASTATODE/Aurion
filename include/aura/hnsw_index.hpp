#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "aura/common.hpp"
#include "aura/mapped_file.hpp"
#include "aura/sq8.hpp"
#include "aura/thread_pool.hpp"
#include "aura/vector_store.hpp"

namespace aura {

// True if an id may be returned. Rejected nodes are still traversed, which keeps
// the graph connected.
using IdFilter = std::function<bool(VectorId)>;

struct LoadOptions {
    // false skips the CRC-32 check and validates only the structure, so vector
    // pages load lazily.
    bool verify_checksum = true;
};

struct HnswParams {
    // Links per node on upper layers; layer 0 allows 2 * M.
    std::size_t M = 16;
    // Beam width while building.
    std::size_t ef_construction = 200;
    // Seed for layer assignment.
    std::uint64_t seed = 42;
};

// Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016).
//
// Concurrent searches are safe. add(), add_batch(), remove() and compress() must
// not run at the same time as a search; Database takes care of that.
class HnswIndex {
public:
    HnswIndex(std::size_t dim, Metric metric, HnswParams params = {});

    void add(VectorId id, std::span<const float> vec);
    void reserve(std::size_t n);

    // Adds ids.size() vectors stored back to back, using the whole pool. Throws
    // before adding anything if the input is invalid. The resulting graph depends
    // on thread timing and differs between runs.
    void add_batch(std::span<const VectorId> ids, std::span<const float> vectors,
                   ThreadPool& pool);

    // Tombstones a vector: still traversed, never returned. False if the id is
    // unknown or already deleted.
    bool remove(VectorId id);
    bool is_deleted(VectorId id) const;
    // Includes deleted ids.
    bool contains(VectorId id) const { return store_.find(id).has_value(); }
    std::size_t deleted_count() const noexcept { return deleted_count_; }

    // Builds SQ8 codes for the stored vectors. Searches then traverse the graph on
    // codes and re-rank candidates with the exact floats. Later additions are
    // encoded too.
    void compress();
    bool is_compressed() const noexcept { return sq8_ != nullptr; }
    std::size_t code_bytes() const noexcept { return codes_.size(); }

    // Crash-safe save. Format 3 adds an SQ8 section to format 2; formats 1 and 2
    // cannot store a compressed index.
    void save(const std::string& path, std::uint32_t format_version = 3) const;
    // Loads any format version. Formats 2 and 3 are memory-mapped.
    // Throws std::runtime_error if the file is corrupt.
    static std::unique_ptr<HnswIndex> load(const std::string& path, LoadOptions options = {});

    // Size of the mapped index file, 0 if none.
    std::size_t mapped_bytes() const noexcept { return mapping_ ? mapping_->size() : 0; }

    // ef is the layer 0 beam width; at least k is used.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k,
                                     std::size_t ef = 64) const;
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k,
                                     std::size_t ef, const IdFilter* filter) const;

    // Exact distances to the given ids only. Unknown and deleted ids are skipped.
    std::vector<SearchResult> search_exact(std::span<const float> query, std::size_t k,
                                           std::span<const VectorId> ids) const;

    // Exact scan over every stored vector.
    std::vector<SearchResult> search_brute(std::span<const float> query, std::size_t k,
                                           const IdFilter* filter = nullptr) const;

    // Visits every vector that is not deleted.
    void for_each_live(const std::function<void(VectorId, std::span<const float>)>& fn) const;

    std::vector<std::vector<SearchResult>> search_batch(std::span<const float> queries,
                                                        std::size_t num_queries, std::size_t k,
                                                        std::size_t ef, ThreadPool& pool) const;

    // Includes deleted vectors.
    std::size_t size() const noexcept { return store_.size(); }
    std::size_t dim() const noexcept { return store_.dim(); }
    int max_level() const noexcept { return max_level_; }
    const HnswParams& params() const noexcept { return params_; }
    std::size_t memory_bytes() const noexcept;

    std::span<const InternalId> neighbors(InternalId node, int level) const;

private:
    using Candidate = std::pair<float, InternalId>;  // (distance, node)

    float distance(const float* query, InternalId node) const noexcept;
    float distance_between(InternalId a, InternalId b) const noexcept;
    int random_level();

    // Stores the vector and picks its level. Single-threaded.
    InternalId store_node(VectorId id, std::span<const float> vec);
    // Connects a stored node to the graph. Thread-safe.
    void link(InternalId node);
    void ensure_locks(std::size_t n);

    // Distance functors: exact floats or SQ8 codes.
    struct FloatDistance;
    struct Sq8Distance;

    // Beam search on one layer. Returns up to ef candidates, unsorted.
    // kLocked: copy each link list under its node lock (parallel build).
    // kSkipDeleted: traverse deleted and filtered-out nodes without returning them.
    template <bool kLocked, bool kSkipDeleted = false, typename Dist>
    std::vector<Candidate> search_layer(const Dist& dist, const std::vector<Candidate>& entry,
                                        std::size_t ef, int level,
                                        const IdFilter* filter = nullptr) const;
    // Descends to layer 0 and returns up to ef candidates.
    template <typename Dist>
    std::vector<Candidate> search_graph(const Dist& dist, std::size_t ef,
                                        const IdFilter* filter) const;
    static void prefetch(const void* p) noexcept;
    const std::uint8_t* code(InternalId node) const noexcept {
        return codes_.data() + std::size_t{node} * store_.padded_dim();
    }
    // HNSW neighbour selection heuristic.
    std::vector<InternalId> select_neighbors(std::vector<Candidate> candidates,
                                             std::size_t m) const;
    void connect(InternalId node, InternalId neighbor, int level);
    void set_links(InternalId node, int level, const std::vector<InternalId>& links);
    std::size_t max_links(int level) const noexcept { return level == 0 ? m0_ : params_.M; }

    void save_v1(const std::string& path) const;
    void save_mapped(const std::string& path, std::uint32_t version) const;  // formats 2 and 3
    static std::unique_ptr<HnswIndex> load_v1(const std::string& path);
    static std::unique_ptr<HnswIndex> load_mapped(std::shared_ptr<MappedFile> file,
                                                  std::uint32_t version, LoadOptions options);
    void validate_loaded_nodes(const std::string& path, int max_level,
                               std::uint64_t deleted_count) const;

    VectorStore store_;
    HnswParams params_;
    std::size_t m0_;  // 2 * M
    double level_mult_;  // 1 / ln(M)
    std::mt19937_64 rng_;

    // Fixed-size blocks: [count, link_0, ..., link_{m0-1}].
    MappedOrOwned<InternalId> level0_;
    // upper_[node][level - 1]; only about 1/M of nodes have upper layers.
    std::vector<std::vector<std::vector<InternalId>>> upper_;
    std::vector<std::uint8_t> levels_;  // top level of each node
    std::vector<std::uint8_t> deleted_;  // tombstones
    std::size_t deleted_count_ = 0;

    // Null if not compressed. codes_ holds padded_dim() bytes per node.
    std::unique_ptr<Sq8Quantizer> sq8_;
    MappedOrOwned<std::uint8_t> codes_;

    InternalId entry_point_ = 0;
    int max_level_ = -1;  // -1 = empty

    // Guard each node's link lists during a parallel build.
    std::unique_ptr<std::mutex[]> node_locks_;
    std::size_t lock_count_ = 0;
    // Guards entry_point_ and max_level_ while building.
    std::mutex global_mutex_;

    // Backs store_, level0_ and codes_ after a mapped load.
    std::shared_ptr<MappedFile> mapping_;
};

}  // namespace aura
