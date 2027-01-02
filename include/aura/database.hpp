#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "aura/common.hpp"
#include "aura/hnsw_index.hpp"
#include "aura/metadata.hpp"
#include "aura/tuner.hpp"
#include "aura/thread_pool.hpp"
#include "aura/wal.hpp"

namespace aura {

struct DatabaseOptions {
    std::size_t dim = 0;  // required for a new database
    Metric metric = Metric::L2;
    HnswParams hnsw{};
    // fsync every write before returning. If false, writes are durable only after
    // sync() or checkpoint().
    bool sync_every_write = true;
    // Active segment size at which it is sealed.
    std::size_t seal_threshold = 100'000;
    // Background compaction runs above this many sealed segments.
    std::size_t max_segments = 4;
    std::size_t threads = 0;  // compaction builds; 0 = all cores
    // Search sealed segments with SQ8 codes and re-rank with the exact floats.
    bool compress_segments = true;
    // Filters matching at most this many vectors are answered by exact scan,
    // others by graph search.
    std::size_t exact_search_limit = 2048;
    // search_target() scans the active segment exactly up to this size.
    std::size_t active_exact_limit = 20'000;
};

// A durable vector collection stored in one directory:
//
//   MANIFEST        live segment files and deleted ids
//   seg_<n>.aidx    sealed segments: immutable, memory-mapped HNSW indexes
//   seg_<n>.meta    metadata of each segment
//   wal.log         writes since the last seal
//
// Writes go to the WAL, then to the in-memory active segment. At seal_threshold
// the active segment is saved as a sealed one, the MANIFEST is replaced
// atomically, and the WAL is emptied. compact() merges sealed segments and drops
// deleted vectors.
//
// Thread-safe. Sealed segments are read without locks; searches share the
// active segment with writers.
class Database {
public:
    static std::unique_ptr<Database> open(const std::string& dir, DatabaseOptions options);
    ~Database();
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    void add(VectorId id, std::span<const float> vec, const Metadata& metadata = {});
    // Adds ids.size() vectors stored back to back, with one fsync per batch.
    // metadata is empty or has one entry per id. Throws before adding anything if
    // the input is invalid.
    void add_batch(std::span<const VectorId> ids, std::span<const float> vectors,
                   std::span<const Metadata> metadata = {});
    bool remove(VectorId id);

    // With a filter, only vectors whose metadata matches are returned.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k,
                                     std::size_t ef = 64, const Filter* filter = nullptr) const;
    std::optional<Metadata> get_metadata(VectorId id) const;  // nullopt if absent or deleted

    // Searches with the smallest ef whose measured recall reaches target_recall,
    // chosen per segment. Curves are first measured with the segment's own vectors
    // and re-measured once 32 real queries have been seen. Recall is measured at
    // k = 10; ef is scaled up for larger k.
    std::vector<SearchResult> search_target(std::span<const float> query, std::size_t k,
                                            double target_recall = 0.95,
                                            const Filter* filter = nullptr) const;

    struct SegmentTuning {
        std::uint64_t segment;  // UINT64_MAX = the active segment
        std::size_t size;
        std::size_t ef;  // 0 = exact scan
        double recall;  // measured at ef
        bool from_real_queries;
    };
    // What search_target() would use for each segment.
    std::vector<SegmentTuning> tuning_report(double target_recall = 0.95) const;

    void sync();
    void checkpoint();  // seals the active segment
    bool compact();  // false if there was nothing to merge

    // Calls compact() whenever there are more than max_segments sealed segments.
    void start_background_compaction(std::chrono::milliseconds check_every);
    void stop_background_compaction();

    std::size_t size() const;  // live vectors
    std::size_t segment_count() const;
    std::size_t wal_bytes() const;
    std::size_t replayed_on_open() const noexcept { return replayed_; }
    const std::string& dir() const noexcept { return dir_; }
    std::size_t dim() const noexcept { return options_.dim; }
    Metric metric() const noexcept { return options_.metric; }

private:
    struct Segment {
        std::uint64_t id;
        std::shared_ptr<const HnswIndex> index;
    };
    using SegmentList = std::vector<Segment>;

    Database(std::string dir, DatabaseOptions options);
    void apply(const WalRecord& r);  // WAL replay
    void seal_locked();  // requires write_mutex_
    void insert_locked(VectorId id, std::span<const float> vec, const Metadata& metadata);
    void save_segment_metadata(std::uint64_t id, std::span<const VectorId> ids);
    std::string meta_path(std::uint64_t id) const;

    // Returns the ef for an index (segment is null for the active one), or 0 for an
    // exact scan.
    using EfPolicy = std::function<std::size_t(const HnswIndex&, const Segment*)>;
    std::vector<SearchResult> search_impl(std::span<const float> query, std::size_t k,
                                          const Filter* filter, const EfPolicy& ef_of) const;
    RecallCurve curve_for(const HnswIndex& index, const Segment* segment) const;
    void check_target(double target_recall) const;
    // sealed_seq: every write up to this one is in the segments or the MANIFEST.
    void write_manifest_locked(const SegmentList& segments, std::uint64_t sealed_seq);
    std::shared_ptr<const SegmentList> sealed() const;
    std::string segment_path(std::uint64_t id) const;

    std::string dir_;
    DatabaseOptions options_;
    std::size_t replayed_ = 0;

    // Lock order: write, deleted, active, sealed, tuning.
    // Serializes add, remove, seal and the final swap of a compaction.
    mutable std::mutex write_mutex_;
    std::unique_ptr<WalWriter> wal_;
    std::unordered_set<VectorId> all_ids_;  // includes deleted ids not yet compacted
    std::uint64_t next_segment_id_ = 0;
    std::uint64_t last_seq_ = 1;    // of the newest WAL record
    std::uint64_t sealed_seq_ = 0;  // as stored in the MANIFEST

    mutable std::shared_mutex active_mutex_;
    std::unique_ptr<HnswIndex> active_;

    // Replaced, never modified, so a search can keep using its own copy.
    mutable std::mutex sealed_mutex_;
    std::shared_ptr<const SegmentList> sealed_;

    // Guards deleted_ and metadata_.
    mutable std::shared_mutex deleted_mutex_;
    std::unordered_set<VectorId> deleted_;
    std::unordered_map<VectorId, Metadata> metadata_;

    std::mutex compaction_mutex_;  // one compaction at a time

    mutable std::mutex tuning_mutex_;
    mutable std::map<std::uint64_t, RecallCurve> sealed_curves_;
    mutable RecallCurve active_curve_;
    mutable const HnswIndex* active_curve_index_ = nullptr;
    mutable std::size_t active_curve_size_ = 0;
    // Ring buffer of recent search_target() queries.
    static constexpr std::size_t kQueryMemory = 64;
    static constexpr std::size_t kQueriesToLearn = 32;
    mutable std::vector<float> recent_queries_;
    mutable std::size_t queries_seen_ = 0;
    std::unique_ptr<ThreadPool> pool_;

    std::thread background_;
    std::mutex background_mutex_;
    std::condition_variable background_cv_;
    bool background_stop_ = false;
};

}  // namespace aura
