#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/memory/memory.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rvlabs::memory {

struct CacheConfig {
    std::size_t capacity_bytes = 32 * 1024;
    std::size_t line_size = 64;
    std::size_t associativity = 8;
    std::size_t hit_latency = 1;
    std::size_t miss_latency = 50;
};

enum class CachePolicy { DirectMapped, SetAssociative, FullyAssociative };
enum class ReplacementPolicy { LRU, FIFO, Random };

template <typename T>
struct CacheRead {
    T value{};
    cycle_t latency = 0;
};

class Cache {
public:
    struct Statistics {
        u64 reads = 0;
        u64 writes = 0;
        u64 hits = 0;
        u64 misses = 0;
        u64 evictions = 0;
        [[nodiscard]] double hit_rate() const noexcept {
            const u64 total = hits + misses;
            return total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
        }
    };

    Cache(Memory& backing, CacheConfig config = {},
          CachePolicy policy = CachePolicy::SetAssociative,
          ReplacementPolicy replacement = ReplacementPolicy::LRU);

    void reset() noexcept;
    [[nodiscard]] const CacheConfig& config() const noexcept { return config_; }
    [[nodiscard]] const Statistics& statistics() const noexcept { return stats_; }
    void validate(address_t address, std::size_t width) const;

    [[nodiscard]] CacheRead<u8> read8(address_t address);
    [[nodiscard]] CacheRead<u16> read16(address_t address);
    [[nodiscard]] CacheRead<u32> read32(address_t address);
    [[nodiscard]] CacheRead<u64> read64(address_t address);

    [[nodiscard]] cycle_t write8(address_t address, u8 value);
    [[nodiscard]] cycle_t write16(address_t address, u16 value);
    [[nodiscard]] cycle_t write32(address_t address, u32 value);
    [[nodiscard]] cycle_t write64(address_t address, u64 value);

private:
    struct Line {
        bool valid = false;
        u64 tag = 0;
        u64 inserted = 0;
        u64 touched = 0;
        std::vector<u8> bytes;
    };

    Memory& backing_;
    CacheConfig config_;
    CachePolicy policy_;
    ReplacementPolicy replacement_;
    std::size_t set_count_ = 0;
    std::vector<std::vector<Line>> sets_;
    Statistics stats_{};
    u64 stamp_ = 0;
    u64 random_state_ = 0x9E3779B97F4A7C15ULL;

    [[nodiscard]] cycle_t touch(address_t address);
    [[nodiscard]] Line* find_line(address_t address) noexcept;
    [[nodiscard]] const Line* find_line(address_t address) const noexcept;
    [[nodiscard]] Line& fill_line(address_t address);
    void validate_range(address_t address, std::size_t width) const;
    [[nodiscard]] u64 read_value(address_t address, std::size_t width, cycle_t& latency);
    [[nodiscard]] cycle_t write_value(address_t address, u64 value, std::size_t width);
};

} // namespace rvlabs::memory
