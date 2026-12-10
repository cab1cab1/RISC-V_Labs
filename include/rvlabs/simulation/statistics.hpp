#pragma once

#include "rvlabs/common/types.hpp"

namespace rvlabs::simulation {

struct Statistics {
    u64 cycles = 0;

    u64 instructions = 0;

    u64 stalls = 0;

    u64 branch_predictions = 0;

    u64 branch_mispredictions = 0;

    u64 cache_hits = 0;

    u64 cache_misses = 0;

    void reset() noexcept {
        *this = {};
    }

    [[nodiscard]]
    double ipc() const noexcept {
        return cycles == 0
            ? 0.0
            : static_cast<double>(instructions) /
              static_cast<double>(cycles);
    }
};

} // namespace rvlabs::simulation
