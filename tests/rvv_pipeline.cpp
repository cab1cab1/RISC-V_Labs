#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <iostream>

namespace {
using rvlabs::u32;

constexpr u32 vsetvli(unsigned rd, unsigned rs1, unsigned vtype) {
    return ((vtype & 0x7FFU) << 20U) | ((rs1 & 31U) << 15U) |
        (7U << 12U) | ((rd & 31U) << 7U) | 0x57U;
}
constexpr u32 vector_rr(unsigned funct6, unsigned vm, unsigned vs2,
                        unsigned vs1, unsigned vd, unsigned funct3 = 0) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((vs1 & 31U) << 15U) |
        ((funct3 & 7U) << 12U) | ((vd & 31U) << 7U) | 0x57U;
}
constexpr u32 vector_vx(unsigned funct6, unsigned vm, unsigned vs2,
                        unsigned rs1, unsigned vd, unsigned funct3 = 4) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((rs1 & 31U) << 15U) |
        ((funct3 & 7U) << 12U) | ((vd & 31U) << 7U) | 0x57U;
}
constexpr u32 vector_vi(unsigned funct6, unsigned vm, unsigned vs2,
                        unsigned imm, unsigned vd) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((imm & 31U) << 15U) |
        (3U << 12U) | ((vd & 31U) << 7U) | 0x57U;
}
constexpr u32 vle32(unsigned vd, unsigned base) {
    return (1U << 25U) | ((base & 31U) << 15U) | (6U << 12U) |
        ((vd & 31U) << 7U) | 0x07U;
}
constexpr u32 vse32(unsigned vs3, unsigned base) {
    return (1U << 25U) | ((base & 31U) << 15U) | (6U << 12U) |
        ((vs3 & 31U) << 7U) | 0x27U;
}
constexpr u32 csr(unsigned address, unsigned rs1, unsigned funct3, unsigned rd) {
    return ((address & 0xFFFU) << 20U) | ((rs1 & 31U) << 15U) |
        ((funct3 & 7U) << 12U) | ((rd & 31U) << 7U) | 0x73U;
}
}

int main() {
    using namespace rvlabs;
    memory::Memory memory(256);
    memory.write32(0, 0x00400093U);                 // addi x1,x0,4
    memory.write32(4, vsetvli(2, 1, 0x10));         // e32,m1; x2=vl
    memory.write32(8, vector_rr(0x00, 1, 1, 2, 3)); // vadd.vv v3,v1,v2
    memory.write32(12, vector_vx(0x00, 1, 1, 1, 4));// vadd.vx v4,v1,x1
    memory.write32(16, vector_vi(0x00, 1, 1, 3, 5));// vadd.vi v5,v1,3
    memory.write32(20, vector_vx(0x10, 1, 0, 16, 6, 6)); // vcpop.m x6,v0
    memory.write32(24, csr(0xC20, 0, 2, 7));        // csrrs x7,vl,x0
    memory.write32(28, 0x08000413U);                // addi x8,x0,128
    memory.write32(32, 0x0A000493U);                // addi x9,x0,160
    memory.write32(36, vle32(8, 8));                 // vle32.v v8,(x8)
    memory.write32(40, vse32(8, 9));                 // vse32.v v8,(x9)
    memory.write32(44, 0x00100073U);                // ebreak
    memory.write32(128, 101U); memory.write32(132, 202U);
    memory.write32(136, 303U); memory.write32(140, 404U);

    cpu::PipelineCPU pipeline(memory);
    pipeline.vector_unit().write(0, {0b1011U, 0U, 0U, 0U});
    pipeline.vector_unit().write(1, {1U, 2U, 3U, 4U});
    pipeline.vector_unit().write(2, {10U, 20U, 30U, 40U});
    pipeline.run(100);

    const auto fail = [](int code) {
        std::cerr << "RVV pipeline regression failed at check " << code << "\n";
        return code;
    };
    if (!pipeline.halted()) return fail(1);
    if (pipeline.vector_unit().vl() != 4U || pipeline.read_register(2) != 4U) return fail(2);
    if (pipeline.vector_unit().read(3) != std::array<u32, 4>{11U, 22U, 33U, 44U}) return fail(3);
    if (pipeline.vector_unit().read(4) != std::array<u32, 4>{5U, 6U, 7U, 8U}) return fail(4);
    if (pipeline.vector_unit().read(5) != std::array<u32, 4>{4U, 5U, 6U, 7U}) return fail(5);
    if (pipeline.read_register(6) != 3U || pipeline.read_register(7) != 4U) return fail(6);
    if (pipeline.vector_unit().read(8) != std::array<u32, 4>{101U, 202U, 303U, 404U}) return fail(8);
    if (memory.read32(160) != 101U || memory.read32(164) != 202U ||
        memory.read32(168) != 303U || memory.read32(172) != 404U) return fail(9);
    if (pipeline.statistics().traps != 0U) return fail(7);
    // A vector load fault after two completed elements must preserve vstart.
    memory::Memory fault_memory(256);
    fault_memory.write32(248, 501U);
    fault_memory.write32(252, 502U);
    fault_memory.write32(0, 0x00400093U); // addi x1,x0,4
    fault_memory.write32(4, 0x0F800413U); // addi x8,x0,248
    fault_memory.write32(8, vsetvli(2, 1, 0x10));
    fault_memory.write32(12, vle32(8, 8));
    cpu::PipelineCPU fault_pipeline(fault_memory);
    fault_pipeline.csrs().write(cpu::CSRFile::MTVEC, 0x1000U);
    for (int i = 0; i < 7; ++i) fault_pipeline.tick();
    if (fault_pipeline.statistics().traps == 0U ||
        fault_pipeline.csrs().read(cpu::CSRFile::MCAUSE) != 5U ||
        fault_pipeline.vector_unit().vstart() != 2U) return fail(11);
    if (fault_pipeline.vector_unit().read(8) != std::array<u32,4>{501U,502U,0U,0U}) return fail(12);

    std::cout << "RVV integer pipeline tests passed.\n";
    return 0;
}
