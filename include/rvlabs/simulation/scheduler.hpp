#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/simulation/clock.hpp"
#include "rvlabs/simulation/statistics.hpp"

#include <functional>
#include <vector>

namespace rvlabs::simulation {

class Scheduler {
public:
    using TickCallback = std::function<void(cycle_t)>;

    explicit Scheduler(u64 frequency_hz = 1'000'000'000ULL);

    void add_tick_callback(TickCallback callback);

    void tick();

    void run(cycle_t cycle_count);

    void reset();

    [[nodiscard]]
    const Clock& clock() const noexcept {
        return clock_;
    }

    [[nodiscard]]
    const Statistics& statistics() const noexcept {
        return statistics_;
    }

    [[nodiscard]]
    Statistics& statistics() noexcept {
        return statistics_;
    }

private:
    Clock clock_;

    Statistics statistics_{};

    std::vector<TickCallback> callbacks_;
};

} // namespace rvlabs::simulation
