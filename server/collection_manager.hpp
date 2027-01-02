#pragma once

#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "aura/database.hpp"

namespace aura {

// Name already taken (HTTP 409).
struct CollectionExists : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string metric_name(Metric m);
std::optional<Metric> parse_metric(const std::string& name);  // "l2", "ip" or "cosine"

// Named collections, each backed by its own Database:
//
//   <data_dir>/<name>/collection.json   {"dim": 128, "metric": "cosine"}
//   <data_dir>/<name>/db/
//
// collection.json sits outside db/ because Database::open() deletes files its
// MANIFEST doesn't list.
//
// Thread-safe. A request holding a shared_ptr keeps its collection alive even
// if another request drops it.
class CollectionManager {
public:
    // Opens existing collections under data_dir, creating it if missing.
    explicit CollectionManager(std::string data_dir, bool background_compaction = true);

    std::shared_ptr<Database> create(const std::string& name, std::size_t dim, Metric metric);
    std::shared_ptr<Database> get(const std::string& name) const;  // nullptr if unknown
    bool drop(const std::string& name);
    std::vector<std::string> list() const;
    void checkpoint_all();

    // 1-64 letters, digits, '_' or '-': safe as a directory name.
    static bool valid_name(const std::string& name);

private:
    std::shared_ptr<Database> open_collection(const std::string& name, std::size_t dim, Metric metric);

    std::string data_dir_;
    bool background_compaction_;
    mutable std::shared_mutex mutex_;
    std::map<std::string, std::shared_ptr<Database>> collections_;
};

}  // namespace aura
