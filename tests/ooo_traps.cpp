#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/cpu/csr.hpp"
#include "rvlabs/memory/memory.hpp"

#include <iostream>
#include <vector>

namespace {
using namespace rvlabs;
using namespace rvlabs::cpu;

OoInstruction immediate(u8 rd, i64 value) {
    OoInstruction instruction{};
    instruction.opcode = OoOpcode::AddImmediate;
    instruction.rd = rd;
    instruction.immediate = value;
    return instruction;
}

OoInstruction load(u8 rd, u8 base, i64 offset, u8 width) {
    OoInstruction instruction{};
    instruction.opcode = OoOpcode::Load;
    instruction.rd = rd;
    instruction.rs1 = base;
    instruction.immediate = offset;
    instruction.memory_width = width;
    instruction.unsigned_load = true;
    return instruction;
}

OoInstruction store(u8 base, u8 source, i64 offset, u8 width) {
    OoInstruction instruction{};
    instruction.opcode = OoOpcode::Store;
    instruction.rs1 = base;
    instruction.rs2 = source;
    instruction.immediate = offset;
    instruction.memory_width = width;
    return instruction;
}
}

int main() {
    using namespace rvlabs;
    using namespace rvlabs::cpu;
    int failures = 0;
#define CHECK(condition) do { if (!(condition)) { std::cerr << "CHECK failed: " #condition << '\n'; ++failures; } } while (false)

    // A slow older divide and store must retire before the younger fault is
    // delivered. Younger speculative writes must not become architectural.
    memory::Memory memory(512);
    memory.write32(256, 0xAABBCCDDU);
    OoOConfig config{};
    config.dispatch_width = 4;
    config.issue_width = 4;
    config.commit_width = 1;
    OoOCore core({
        immediate(1, 256),
        immediate(2, 0x11223344),
        immediate(3, 100),
        immediate(4, 2),
        {OoOpcode::Div, 5, 3, 4},
        store(1, 2, 0, 4),
        load(6, 1, 1, 4),
        immediate(7, 77),
        store(1, 2, 4, 4),
        {OoOpcode::Halt}
    }, memory, config);
    core.csrs().write(CSRFile::MTVEC, 0x1000);
    core.run(300);

    CHECK(core.halted());
    CHECK(core.last_trap().valid);
    CHECK(core.last_trap().cause == OoOTrapCause::LoadAddressMisaligned);
    CHECK(core.last_trap().pc == 24);
    CHECK(core.last_trap().value == 257);
    CHECK(core.csrs().read(CSRFile::MEPC) == 24);
    CHECK(core.csrs().read(CSRFile::MCAUSE) ==
        static_cast<u64>(OoOTrapCause::LoadAddressMisaligned));
    CHECK(core.read_register(5) == 50);
    CHECK(core.read_register(7) == 0);
    CHECK(memory.read32(256) == 0x11223344U);
    CHECK(memory.read32(260) == 0);
    CHECK(core.statistics().retired == 6);
    CHECK(core.reorder_buffer_size() == 0);
    CHECK(core.reservation_station_size() == 0);

    // Hold an older divide in flight while a younger load fault completes.
    // Once the divide retires, assert an interrupt with the faulting load at
    // ROB head: the synchronous exception must take priority at that boundary.
    OoOConfig priority_config{};
    priority_config.dispatch_width = 4;
    priority_config.issue_width = 4;
    priority_config.commit_width = 1;
    OoOCore priority({
        immediate(1, 513),
        immediate(2, 100),
        immediate(3, 2),
        {OoOpcode::Div, 4, 2, 3},
        load(5, 1, 0, 4),
        immediate(6, 99),
        {OoOpcode::Halt}
    }, memory, priority_config);
    priority.csrs().write(CSRFile::MTVEC, 0x1000);
    priority.csrs().write(CSRFile::MSTATUS, u64{1} << 3U);
    priority.csrs().write(CSRFile::MIE, u64{1} << 11U);
    for (unsigned cycle = 0; cycle < 100 && priority.statistics().retired < 4; ++cycle)
        priority.tick();
    CHECK(priority.statistics().retired == 4);
    priority.csrs().write(CSRFile::MIP, u64{1} << 11U);
    priority.tick();
    CHECK(priority.last_trap().valid);
    CHECK(!priority.last_trap().interrupt);
    CHECK(priority.last_trap().cause == OoOTrapCause::LoadAddressMisaligned);
    CHECK(priority.csrs().read(CSRFile::MEPC) == 16);
    CHECK(priority.read_register(6) == 0);

    std::cout << "OoO precise trap recovery tests passed.\n";
    return failures == 0 ? 0 : 1;
}
