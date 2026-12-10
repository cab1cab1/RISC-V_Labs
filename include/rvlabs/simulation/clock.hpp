#pragma once

#include "rvlabs/common/types.hpp"

namespace rvlabs::simulation {

class Clock {
public:
    explicit Clock(u64 frequency_hz = 1'000'000'000ULL);

    void tick() noexcept;

    void reset() noexcept;

    [[nodiscard]]
    cycle_t cycles() const noexcept {
        return cycles_;
    }

    [[nodiscard]]
    u64 frequency() const noexcept {
        return frequency_hz_;
    }

    [[nodiscard]]
    double elapsed_seconds() const noexcept;

private:
    u64 frequency_hz_;
    cycle_t cycles_ = 0;
};

} // namespace rvlabs::simulation
