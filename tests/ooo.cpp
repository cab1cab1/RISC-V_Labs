#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/common/errors.hpp"

#include <iostream>
#include <vector>

int main() {
    using namespace rvlabs::cpu;
    int failures = 0;
#define CHECK(x) do { if (!(x)) { std::cerr << "CHECK failed: " #x << '\\n'; ++failures; } } while (false)

    std::vector<OoInstruction> program{
        {OoOpcode::AddImmediate, 1, 0, 0, 10}, // x1 = 10
        {OoOpcode::AddImmediate, 2, 0, 0, 3},  // x2 = 3
        {OoOpcode::Div, 3, 1, 2, 0},           // slow: x3 = 3
        {OoOpcode::Add, 4, 1, 2, 0},           // independent: x4 = 13
        {OoOpcode::Add, 5, 3, 4, 0},           // waits for x3 and x4
        {OoOpcode::Halt, 0, 0, 0, 0}
    };
    OoOCore core(program);
    core.run(200);
    CHECK(core.halted());
    CHECK(core.read_register(1) == 10);
    CHECK(core.read_register(2) == 3);
    CHECK(core.read_register(3) == 3);
    CHECK(core.read_register(4) == 13);
    CHECK(core.read_register(5) == 16);
    CHECK(core.read_register(0) == 0);
    CHECK(core.statistics().retired == 5);
    CHECK(core.statistics().out_of_order_completions > 0);
    CHECK(core.reorder_buffer_size() == 0);
    CHECK(core.reservation_station_size() == 0);

    // Same architectural destination is renamed independently (WAW).
    OoOCore waw({
        {OoOpcode::AddImmediate, 1, 0, 0, 7},
        {OoOpcode::AddImmediate, 1, 0, 0, 19},
        {OoOpcode::AddImmediate, 2, 1, 0, 1},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    waw.run(100);
    CHECK(waw.read_register(1) == 19);
    CHECK(waw.read_register(2) == 20);

    OoOCore signed_div({
        {OoOpcode::AddImmediate, 1, 0, 0, -21},
        {OoOpcode::AddImmediate, 2, 0, 0, 4},
        {OoOpcode::Div, 3, 1, 2, 0},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    signed_div.run(100);
    CHECK(signed_div.read_register(3) == static_cast<rvlabs::u64>(-5));

    bool rejected_configuration = false;
    try {
        OoOCore invalid({}, OoOConfig{32});
        (void)invalid;
    } catch (const rvlabs::Error&) {
        rejected_configuration = true;
    }
    CHECK(rejected_configuration);

    // Reset restores the initial rename map and architectural state.
    core.reset();
    CHECK(core.read_register(1) == 0);
    CHECK(core.statistics().cycles == 0);

    return failures == 0 ? 0 : 1;
}
