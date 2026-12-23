#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <iostream>
#include <vector>

namespace {
using rvlabs::u32;

constexpr u32 addi(unsigned rd, unsigned rs1, int imm) {
    return ((static_cast<u32>(imm) & 0xFFFU) << 20U) |
        ((rs1 & 31U) << 15U) | ((rd & 31U) << 7U) | 0x13U;
}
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
    using namespace rvlabs::cpu;
    memory::Memory memory(256);
    memory.write32(128, 100U); memory.write32(132, 200U);
    memory.write32(136, 300U); memory.write32(140, 400U);
    const std::vector<u32> raw{
        addi(1, 0, 4),                  // AVL = 4
        vsetvli(2, 1, 0x10),           // e32,m1; x2 = vl
        vector_rr(0x00, 1, 1, 2, 3),   // vadd.vv v3,v1,v2
        vector_vx(0x00, 1, 1, 1, 4),   // vadd.vx v4,v1,x1
        vector_vx(0x10, 1, 0, 16, 6, 6), // vcpop.m x6,v0
        csr(0xC20, 0, 2, 7),           // csrrs x7,vl,x0
        addi(8, 0, 128),
        addi(9, 0, 160),
        vle32(8, 8),                   // vle32.v v8,(x8)
        vector_rr(0x00, 1, 8, 2, 9),   // vadd.vv v9,v8,v2
        addi(10, 0, 1),
        csr(0x009, 10, 1, 0),          // csrrw x0,vxsat,x10
        vse32(9, 9),                   // vse32.v v9,(x9)
        0x00100073U                    // ebreak
    };
    OoOCore core(OoOCore::decode_rv64(raw), memory);
    core.vector_unit().write(0, {0b1011U, 0U, 0U, 0U});
    core.vector_unit().write(1, {1U, 2U, 3U, 4U});
    core.vector_unit().write(2, {10U, 20U, 30U, 40U});
    core.run(300);

    const auto fail=[](int n) {
        std::cerr << "OoO RVV regression failed at check " << n << "\n";
        return n;
    };
    if (!core.halted()) return fail(1);
    if (core.read_register(2) != 4U || core.vector_unit().vl() != 4U) return fail(2);
    if (core.vector_unit().read(3) != std::array<u32,4>{11U,22U,33U,44U}) return fail(3);
    if (core.vector_unit().read(4) != std::array<u32,4>{5U,6U,7U,8U}) return fail(4);
    if (core.read_register(6) != 3U || core.read_register(7) != 4U) return fail(5);
    if (core.vector_unit().read(8) != std::array<u32,4>{100U,200U,300U,400U}) return fail(6);
    if (core.vector_unit().read(9) != std::array<u32,4>{110U,220U,330U,440U}) return fail(8);
    if (memory.read32(160) != 110U || memory.read32(164) != 220U ||
        memory.read32(168) != 330U || memory.read32(172) != 440U) return fail(9);
    if (core.vector_unit().read_csr(RVVUnit::VXSAT) != 1U) return fail(10);
    if (core.last_trap().valid) return fail(7);
    std::cout << "OoO RVV integer integration tests passed.\n";
    return 0;
}
