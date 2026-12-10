#pragma once

#include "rvlabs/common/types.hpp"

#include <array>
#include <cstddef>

namespace rvlabs::gpu {

struct Vector128 {
    static constexpr std::size_t LANE_COUNT = 4;

    std::array<u32, LANE_COUNT> lanes{};

    [[nodiscard]]
    constexpr u32& operator[](std::size_t index) {
        return lanes[index];
    }

    [[nodiscard]]
    constexpr const u32& operator[](std::size_t index) const {
        return lanes[index];
    }

    constexpr bool operator==(const Vector128&) const = default;
};

static_assert(sizeof(Vector128) == 16);

} // namespace rvlabs::gpu
