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

void Scheduler::tick() {
    clock_.tick();
    statistics_.cycles = clock_.cycles();
    for (const auto& callback : callbacks_) callback(clock_.cycles());
}

void Scheduler::run(cycle_t cycle_count) {
    for (cycle_t cycle = 0; cycle < cycle_count; ++cycle) tick();
}

void Scheduler::reset() {
    clock_.reset();
    statistics_.reset();
}

} // namespace rvlabs::simulation
