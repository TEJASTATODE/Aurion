#pragma once

#include <nlohmann/json.hpp>

#include "aura/metadata.hpp"
#include "collection_manager.hpp"

namespace httplib {
class Server;
}

namespace aura {

// JSON conversion. Filters use MongoDB syntax: $eq $ne $lt $lte $gt $gte $in
// $exists $and $or $not. Invalid input throws std::invalid_argument (HTTP 400).
Metadata metadata_from_json(const nlohmann::json& j);
nlohmann::json metadata_to_json(const Metadata& m);
Filter filter_from_json(const nlohmann::json& j);

// Registers the REST endpoints:
//   GET    /health
//   GET    /collections
//   PUT    /collections/{name}              {"dim": 128, "metric": "cosine"}
//   GET    /collections/{name}
//   DELETE /collections/{name}
//   POST   /collections/{name}/vectors      {"vectors": [{"id", "values", "metadata"?}, ...]}
//   GET    /collections/{name}/vectors/{id}
//   DELETE /collections/{name}/vectors/{id}
//   POST   /collections/{name}/search       {"vector", "k"?, "target_recall"? | "ef"?, "filter"?}
//   GET    /collections/{name}/tuning       ?target_recall=0.95
//   POST   /collections/{name}/checkpoint
//   POST   /collections/{name}/compact
// Errors are {"error": "..."} with status 400, 404, 409 or 500.
void register_routes(httplib::Server& server, CollectionManager& collections);

}  // namespace aura
