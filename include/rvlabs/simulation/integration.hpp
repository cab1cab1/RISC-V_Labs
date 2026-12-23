#pragma once

#include "rvlabs/simulation/scheduler.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/cpu/multicore.hpp"
#include "rvlabs/cpu/ooo.hpp"

#include <string>
#include <utility>

namespace rvlabs::simulation {

// The referenced component must outlive the Scheduler callback. PipelineCPU
// advances one complete pipeline cycle for each scheduled component tick.
inline void schedule_pipeline(Scheduler& scheduler, std::string name,
                              cpu::PipelineCPU& pipeline,
                              cycle_t period_cycles = 1,
                              cycle_t phase_cycles = 0) {
    scheduler.add_clocked_component(std::move(name), period_cycles,
        [&pipeline](cycle_t) { pipeline.tick(); }, phase_cycles);
}

// MulticorePipelineSystem owns the lockstep core tick; scheduling it as one
// component keeps all cores on the same global edge.
inline void schedule_multicore_pipeline(Scheduler& scheduler, std::string name,
                                        cpu::MulticorePipelineSystem& system,
                                        cycle_t period_cycles = 1,
                                        cycle_t phase_cycles = 0) {
    scheduler.add_clocked_component(std::move(name), period_cycles,
        [&system](cycle_t) { system.tick(); }, phase_cycles);
}

 // OoOCore advances one microarchitectural cycle for each scheduled tick.
inline void schedule_ooo_core(Scheduler& scheduler, std::string name,
                              cpu::OoOCore& core,
                              cycle_t period_cycles = 1,
                              cycle_t phase_cycles = 0) {
    scheduler.add_clocked_component(std::move(name), period_cycles,
        [&core](cycle_t) { core.tick(); }, phase_cycles);
}

} // namespace rvlabs::simulation
