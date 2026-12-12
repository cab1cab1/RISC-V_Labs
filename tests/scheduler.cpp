#include "rvlabs/simulation/scheduler.hpp"
#include "rvlabs/simulation/integration.hpp"
#include "rvlabs/memory/memory.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAILED: " #expr << '\n'; ++failures; } } while (false)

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

    // Drive a real five-stage CPU from the shared scheduler clock.
    memory::Memory pipeline_memory(64);
    pipeline_memory.write32(0, 0x00100093U); // ADDI x1,x0,1
    pipeline_memory.write32(4, 0x00100073U); // EBREAK
    cpu::PipelineCPU pipeline(pipeline_memory);
    simulation::Scheduler integrated(1000);
    simulation::schedule_pipeline(integrated, "pipeline", pipeline, 2, 0);
    integrated.run(30);
    CHECK(pipeline.halted());
    CHECK(pipeline.read_register(1) == 1U);
    CHECK(pipeline.statistics().cycles > 0U);
    CHECK(pipeline.statistics().cycles <= 15U); // the halted pipeline stops consuming local cycles
    CHECK(integrated.component_tick_counts().at("pipeline") == 15U);

    // A multicore pipeline wrapper is clocked as one synchronized component.
    memory::Memory multicore_memory(128);
    multicore_memory.write32(0, 0x00100093U);  // core 0: ADDI x1,x0,1
    multicore_memory.write32(4, 0x00100073U);
    multicore_memory.write32(32, 0x00200113U); // core 1: ADDI x2,x0,2
    multicore_memory.write32(36, 0x00100073U);
    cpu::MulticorePipelineSystem multicore(multicore_memory, 2);
    multicore.set_entry_point(0, 0);
    multicore.set_entry_point(1, 32);
    simulation::Scheduler multicore_clock(1000);
    simulation::schedule_multicore_pipeline(multicore_clock, "multicore", multicore);
    multicore_clock.run(20);
    CHECK(multicore.halted());
    CHECK(multicore.core(0).read_register(1) == 1U);
    CHECK(multicore.core(1).read_register(2) == 2U);
    CHECK(multicore_clock.component_tick_counts().at("multicore") == 20U);


    // Clock the OoO engine from the same deterministic scheduler.
    cpu::OoOCore scheduled_ooo({
        {cpu::OoOpcode::AddImmediate, 1, 0, 0, 4},
        {cpu::OoOpcode::AddImmediate, 2, 1, 0, 3},
        {cpu::OoOpcode::Halt, 0, 0, 0, 0}
    });
    simulation::Scheduler ooo_clock(1000);
    simulation::schedule_ooo_core(ooo_clock, "ooo", scheduled_ooo, 2, 0);
    ooo_clock.run(100);
    CHECK(scheduled_ooo.halted());
    CHECK(scheduled_ooo.read_register(1) == 4U);
    CHECK(scheduled_ooo.read_register(2) == 7U);
    CHECK(ooo_clock.component_tick_counts().at("ooo") == 50U);

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
