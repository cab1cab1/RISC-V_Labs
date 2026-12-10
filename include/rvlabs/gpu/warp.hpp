#pragma once

#include "rvlabs/gpu/lane.hpp"

#include <array>
#include <bitset>
#include <cstddef>

namespace rvlabs::gpu {

class Warp {
public:
    static constexpr std::size_t SIZE = 32;

    using ActiveMask = std::bitset<SIZE>;

    Warp() = default;

    [[nodiscard]]
    Lane& lane(std::size_t index);

    [[nodiscard]]
    const Lane& lane(std::size_t index) const;

    [[nodiscard]]
    ActiveMask active_mask() const noexcept {
        return active_mask_;
    }

    void set_active(std::size_t index, bool active);

    [[nodiscard]]
    bool complete() const noexcept;

private:
    std::array<Lane, SIZE> lanes_{};
    ActiveMask active_mask_{};
};

} // namespace rvlabs::gpu
