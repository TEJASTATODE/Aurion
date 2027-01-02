#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "aura/common.hpp"

namespace aura {

enum class WalOp : std::uint8_t { Add = 1, Remove = 2 };

struct WalRecord {
    WalOp op;
    VectorId id;
    std::vector<float> vector;  // empty for Remove
    std::string metadata;  // encoded; empty = none
    std::uint64_t seq = 0;  // position in the history of writes; 0 = not recorded
};

// Append-only write-ahead log. Record layout:
//
//   u32 payload_size | u32 crc32(payload) | payload
//   payload: u8 op [| u64 seq] | u64 id | u32 dim | dim x f32 [| u32 len | metadata]
//
// op is 1 (add), 2 (remove) or 3 (add with metadata), plus 16 if seq is present.
// Logs written before 0.2.1 have no seq.
// A record is durable once sync() returns.
class WalWriter {
public:
    explicit WalWriter(const std::string& path);
    ~WalWriter();
    WalWriter(const WalWriter&) = delete;
    WalWriter& operator=(const WalWriter&) = delete;

    void append(const WalRecord& record);
    void sync();
    void reset();  // empties the log
    std::uint64_t size_bytes() const noexcept { return size_; }

private:
    std::string path_;
    int fd_ = -1;
    std::uint64_t size_ = 0;
};

struct WalReadResult {
    std::vector<WalRecord> records;
    std::uint64_t valid_bytes = 0;  // length of the valid prefix
    bool torn_tail = false;  // invalid bytes follow the valid prefix
};

// Stops at the first incomplete or corrupt record. A missing file is an empty log.
WalReadResult read_wal(const std::string& path);

// Drops everything after bytes, durably.
void truncate_wal(const std::string& path, std::uint64_t bytes);

}  // namespace aura
