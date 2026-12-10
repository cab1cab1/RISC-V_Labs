#pragma once

#include "rvlabs/common/types.hpp"

#include <cstddef>

namespace rvlabs::constants {

inline constexpr u64 DEFAULT_CLOCK_HZ = 1'000'000'000ULL;

inline constexpr std::size_t CPU_REGISTER_COUNT = 32;

inline constexpr std::size_t GPU_WARP_SIZE = 32;

inline constexpr std::size_t CACHE_LINE_SIZE = 64;

inline constexpr std::size_t PAGE_SIZE = 4096;

inline constexpr address_t RESET_VECTOR = 0x00000000ULL;

} // namespace rvlabs::constants
