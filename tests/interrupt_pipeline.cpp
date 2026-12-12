#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/cpu/csr.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <cstdint>
#include <iostream>

namespace {
using rvlabs::u32;
using rvlabs::u64;

[[nodiscard]] constexpr u32 encode_i(int immediate, int rs1, int funct3, int rd) {
    return (static_cast<u32>(immediate) & 0xFFFU) << 20U |
        static_cast<u32>(rs1) << 15U |
        static_cast<u32>(funct3) << 12U |
        static_cast<u32>(rd) << 7U | 0x13U;
}
}

int main() {
    using namespace rvlabs;
    using namespace rvlabs::cpu;

    memory::Memory memory(512);
    const std::array<u32, 5> main_program{
        encode_i(1, 0, 0, 1),       // ADDI x1, x0, 1
        encode_i(2, 0, 0, 2),       // ADDI x2, x0, 2
        encode_i(3, 0, 0, 3),       // ADDI x3, x0, 3
        encode_i(4, 0, 0, 4),       // ADDI x4, x0, 4
        0x00100073U                // EBREAK
    };
    for (std::size_t i = 0; i < main_program.size(); ++i)
        memory.write32(static_cast<address_t>(i * 4U), main_program[i]);

    // Handler: record that it ran, then return to the interrupted PC.
    memory.write32(128, encode_i(99, 0, 0, 10));
    memory.write32(132, 0x30200073U); // MRET

    PipelineCPU pipeline(memory);
    pipeline.csrs().write(CSRFile::MTVEC, 128);
    pipeline.csrs().write(CSRFile::MIE, u64{1} << 11U);
    pipeline.csrs().write(CSRFile::MSTATUS, u64{1} << 3U);

    // Let three instructions enter the pipeline, then assert the external
    // interrupt while older work is still in flight.
    pipeline.tick();
    pipeline.tick();
    pipeline.tick();
    pipeline.csrs().write(CSRFile::MIP, u64{1} << 11U);

    for (unsigned cycle = 0; cycle < 32 && !pipeline.csrs().last_trap().interrupt; ++cycle)
        pipeline.tick();

    const auto& trap = pipeline.csrs().last_trap();
    if (!trap.valid || !trap.interrupt || trap.cause != 11) return 1;
    if (pipeline.csrs().read(CSRFile::MEPC) != 12) return 2;
    if (pipeline.read_register(1) != 1 || pipeline.read_register(2) != 2 ||
        pipeline.read_register(3) != 3) return 3;
    // The younger instruction at the saved PC must not execute before the
    // handler has run.
    if (pipeline.read_register(4) != 0) return 4;

    // Clear the level-triggered source before MRET re-enables machine interrupts.
    pipeline.csrs().write(CSRFile::MIP, 0);
    pipeline.run(64);
    if (!pipeline.halted() || !pipeline.drained()) return 5;
    if (pipeline.read_register(10) != 99) return 6;
    if (pipeline.read_register(4) != 4) return 7;
    if (pipeline.csrs().read(CSRFile::MEPC) != 12) return 8;
    if (pipeline.statistics().traps != 1) return 9;

    std::cout << "Precise pipeline interrupt tests passed.\n";
    return 0;
}
