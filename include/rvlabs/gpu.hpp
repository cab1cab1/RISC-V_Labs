#pragma once

#include "rvlabs/gpu/warp.hpp"
#include "rvlabs/common/types.hpp"

#include <cstddef>
#include <vector>

namespace rvlabs::gpu {

class GPU {
public:
    explicit GPU(std::size_t warp_count = 1);

    void reset();

    void tick();

    [[nodiscard]]
    std::size_t warp_count() const noexcept {
        return warps_.size();
    }

    [[nodiscard]]
    Warp& warp(std::size_t index);

    [[nodiscard]]
    const Warp& warp(std::size_t index) const;

    [[nodiscard]]
    cycle_t cycles() const noexcept {
        return cycles_;
    }

private:
    std::vector<Warp> warps_;

    cycle_t cycles_ = 0;
};

} // namespace rvlabs::gpu
