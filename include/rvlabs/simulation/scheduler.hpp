#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/simulation/clock.hpp"
#include "rvlabs/simulation/statistics.hpp"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace rvlabs::simulation {

class Scheduler {
public:
    using TickCallback = std::function<void(cycle_t)>;

    explicit Scheduler(u64 frequency_hz = 1'000'000'000ULL);

    // Runs on every base-clock tick. Kept for source compatibility.
    void add_tick_callback(TickCallback callback);

    // Register a component clocked from the scheduler's base clock.
    // The callback runs when (global_cycle % period_cycles) == phase_cycles.
    // A period of 1 therefore runs every cycle; a phase of 0 runs on the
    // first cycle of each period. Components execute in registration order.
    void add_clocked_component(std::string name, cycle_t period_cycles,
                               TickCallback callback, cycle_t phase_cycles = 0);

    void tick();
    void run(cycle_t cycle_count);
    void reset();

    [[nodiscard]] const Clock& clock() const noexcept { return clock_; }
    [[nodiscard]] const Statistics& statistics() const noexcept { return statistics_; }
    [[nodiscard]] Statistics& statistics() noexcept { return statistics_; }
    [[nodiscard]] const std::map<std::string, u64>& component_tick_counts() const noexcept {
        return component_ticks_;
    }

private:
    struct ClockedComponent {
        std::string name;
        cycle_t period = 1;
        cycle_t phase = 0;
        TickCallback callback;
    };

    Clock clock_;
    Statistics statistics_{};
    std::vector<TickCallback> callbacks_;
    std::vector<ClockedComponent> components_;
    std::map<std::string, u64> component_ticks_;
};

} // namespace rvlabs::simulation
