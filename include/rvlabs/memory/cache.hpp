#pragma once

#include <cstddef>

namespace rvlabs::memory {

struct CacheConfig {
    std::size_t capacity_bytes = 32 * 1024;
    std::size_t line_size = 64;
    std::size_t associativity = 8;

    std::size_t hit_latency = 1;
    std::size_t miss_latency = 50;
};

enum class CachePolicy {
    DirectMapped,
    SetAssociative,
    FullyAssociative
};

enum class ReplacementPolicy {
    LRU,
    FIFO,
    Random
};

} // namespace rvlabs::memory
