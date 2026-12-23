#include "rvlabs/simulation/scheduler.hpp"

#include <stdexcept>
#include <utility>

namespace rvlabs::simulation {

Clock::Clock(u64 frequency_hz) : frequency_hz_(frequency_hz) {
    if (frequency_hz_ == 0) {
        throw std::invalid_argument("Clock frequency must be greater than zero");
    }
}

void Clock::tick() noexcept { ++cycles_; }
void Clock::reset() noexcept { cycles_ = 0; }

double Clock::elapsed_seconds() const noexcept {
    return static_cast<double>(cycles_) / static_cast<double>(frequency_hz_);
}

Scheduler::Scheduler(u64 frequency_hz) : clock_(frequency_hz) {}

void Scheduler::add_tick_callback(TickCallback callback) {
    if (!callback) throw std::invalid_argument("Tick callback cannot be empty");
    callbacks_.push_back(std::move(callback));
}

void Scheduler::add_clocked_component(std::string name, cycle_t period_cycles,
                                      TickCallback callback, cycle_t phase_cycles) {
    if (name.empty()) throw std::invalid_argument("Component name cannot be empty");
    if (period_cycles == 0) throw std::invalid_argument("Component period must be greater than zero");
    if (phase_cycles >= period_cycles)
        throw std::invalid_argument("Component phase must be smaller than its period");
    if (!callback) throw std::invalid_argument("Component callback cannot be empty");
    if (component_ticks_.contains(name))
        throw std::invalid_argument("Component names must be unique");

    component_ticks_.emplace(name, 0);
    components_.push_back({std::move(name), period_cycles, phase_cycles, std::move(callback)});
}

void Scheduler::tick() {
    clock_.tick();
    const cycle_t current_cycle = clock_.cycles();
    statistics_.cycles = current_cycle;

    for (const auto& callback : callbacks_) callback(current_cycle);

    for (const auto& component : components_) {
        if (current_cycle % component.period != component.phase) continue;
        component.callback(current_cycle);
        ++component_ticks_.at(component.name);
    }
}

void Scheduler::run(cycle_t cycle_count) {
    for (cycle_t cycle = 0; cycle < cycle_count; ++cycle) tick();
}

void Scheduler::reset() {
    clock_.reset();
    statistics_.reset();
    for (auto& [name, count] : component_ticks_) {
        (void)name;
        count = 0;
    }
}

} // namespace rvlabs::simulation
