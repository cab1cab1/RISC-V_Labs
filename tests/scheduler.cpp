#include "rvlabs/simulation/scheduler.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAILED: " #expr << '\\n'; ++failures; } } while (false)

int main() {
    using namespace rvlabs;
    int failures = 0;
    simulation::Scheduler scheduler(1000);
    std::vector<cycle_t> every_cycle;
    std::vector<cycle_t> half_rate;
    std::vector<cycle_t> phased;

    scheduler.add_tick_callback([&](cycle_t cycle) { every_cycle.push_back(cycle); });
    scheduler.add_clocked_component("cpu", 1,
        [&](cycle_t cycle) { every_cycle.push_back(cycle); });
    scheduler.add_clocked_component("gpu", 2,
        [&](cycle_t cycle) { half_rate.push_back(cycle); });
    scheduler.add_clocked_component("memory", 4,
        [&](cycle_t cycle) { phased.push_back(cycle); }, 2);

    scheduler.run(8);
    CHECK(every_cycle.size() == 16); // base callback plus period-1 component
    CHECK(half_rate.size() == 4);
    CHECK(half_rate[0] == 2 && half_rate[3] == 8);
    CHECK(phased.size() == 2);
    CHECK(phased[0] == 2 && phased[1] == 6);
    CHECK(scheduler.component_tick_counts().at("cpu") == 8);
    CHECK(scheduler.component_tick_counts().at("gpu") == 4);
    CHECK(scheduler.component_tick_counts().at("memory") == 2);
    CHECK(scheduler.clock().cycles() == 8);
    CHECK(scheduler.statistics().cycles == 8);

    bool rejected = false;
    try {
        scheduler.add_clocked_component("bad", 0, [](cycle_t) {});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);

    scheduler.reset();
    CHECK(scheduler.clock().cycles() == 0);
    CHECK(scheduler.component_tick_counts().at("cpu") == 0);
    scheduler.tick();
    CHECK(scheduler.component_tick_counts().at("cpu") == 1);

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
