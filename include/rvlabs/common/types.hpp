#pragma once

#include <cstdint>
#include <limits>

namespace rvlabs {

using u8  = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

using i8  = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

using address_t = u64;
using cycle_t = u64;

struct u128 {
    u64 lo = 0;
    u64 hi = 0;

    constexpr u128() = default;

    constexpr u128(u64 value) : lo(value) {}

    constexpr u128(u64 high, u64 low)
        : lo(low), hi(high) {}

    constexpr bool operator==(const u128&) const = default;
};

static_assert(sizeof(u128) == 16);

} // namespace rvlabs
