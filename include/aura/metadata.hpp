#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "aura/common.hpp"

namespace aura {

using Value = std::variant<bool, std::int64_t, double, std::string>;
using Metadata = std::map<std::string, Value>;

// Immutable filter expression, e.g.
//   Filter::eq("category", "shoes") && Filter::lt("price", 100.0)
//
// A missing field never matches. Integers and doubles compare by value; other
// mixed types never match.
class Filter {
public:
    enum class Op : std::uint8_t { Eq, Ne, Lt, Le, Gt, Ge, In, Exists, And, Or, Not };

    static Filter eq(std::string field, Value v);
    static Filter ne(std::string field, Value v);
    static Filter lt(std::string field, Value v);
    static Filter le(std::string field, Value v);
    static Filter gt(std::string field, Value v);
    static Filter ge(std::string field, Value v);
    static Filter in(std::string field, std::vector<Value> values);
    static Filter exists(std::string field);
    static Filter and_(std::vector<Filter> parts);
    static Filter or_(std::vector<Filter> parts);
    static Filter not_(Filter inner);

    friend Filter operator&&(Filter a, Filter b) { return and_({std::move(a), std::move(b)}); }
    friend Filter operator||(Filter a, Filter b) { return or_({std::move(a), std::move(b)}); }
    friend Filter operator!(Filter a) { return not_(std::move(a)); }

    bool matches(const Metadata& m) const;

private:
    struct Node {
        Op op;
        std::string field;
        std::vector<Value> values;  // more than one only for In
        std::vector<Filter> children;
    };
    explicit Filter(std::shared_ptr<const Node> node) : node_(std::move(node)) {}
    static Filter compare(Op op, std::string field, Value v);
    std::shared_ptr<const Node> node_;
};

// Binary encoding used by the WAL and .meta files.
std::string encode_metadata(const Metadata& m);
Metadata decode_metadata(std::string_view bytes);  // throws std::runtime_error if damaged

void save_metadata_file(const std::string& path,
                        const std::vector<std::pair<VectorId, const Metadata*>>& entries);
std::unordered_map<VectorId, Metadata> load_metadata_file(const std::string& path);

}  // namespace aura
