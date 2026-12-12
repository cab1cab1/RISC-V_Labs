#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <cstdint>
#include <iostream>

namespace {
using rvlabs::u32;
[[nodiscard]] constexpr u32 vsetvli(unsigned rd, unsigned rs1, unsigned vtype) {
    return ((vtype & 0x7FFU) << 20U) | ((rs1 & 31U) << 15U) |
        (7U << 12U) | ((rd & 31U) << 7U) | 0x57U;
}
[[nodiscard]] constexpr u32 vector_rr(unsigned funct6, unsigned vm, unsigned vs2,
                                       unsigned vs1, unsigned vd) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((vs1 & 31U) << 15U) |
        ((vd & 31U) << 7U) | 0x57U;
}
[[nodiscard]] constexpr u32 vle32(unsigned vd, unsigned rs1, unsigned vm = 1) {
    return ((vm & 1U) << 25U) | ((rs1 & 31U) << 15U) |
        (6U << 12U) | ((vd & 31U) << 7U) | 0x07U;
}
[[nodiscard]] constexpr u32 vse32(unsigned vs3, unsigned rs1, unsigned vm = 1) {
    return ((vm & 1U) << 25U) | ((vs3 & 31U) << 20U) |
        ((rs1 & 31U) << 15U) | (6U << 12U) | 0x27U;
}
}

int main() {
    using namespace rvlabs;
    memory::Memory memory(256);
    memory.write32(0, vsetvli(3, 1, 0x10)); // VLEN=128, SEW=32, LMUL=1
    memory.write32(4, vector_rr(0x00, 1, 2, 1, 3)); // VADD.VV v3,v1,v2
    memory.write32(8, vle32(4, 4)); // VLE32.V v4,(x4)
    memory.write32(12, vse32(4, 5)); // VSE32.V v4,(x5)
    memory.write32(16, 0x00100073U);

    cpu::CPU processor(memory);
    processor.registers(); // architectural integer register file is read-only through this API
    processor.write_fp_register(0, 0); // no interaction with the FPU register bank
    processor.vector_unit().write(1, {1U, 2U, 3U, 4U});
    processor.vector_unit().write(2, {10U, 20U, 30U, 40U});
    // Set AVL and vector memory base registers through a short scalar prefix.
    memory.write32(0, 0x00400093U); // ADDI x1,x0,4
    memory.write32(4, 0x02000213U); // ADDI x4,x0,32
    memory.write32(8, 0x04000293U); // ADDI x5,x0,64
    memory.write32(12, vsetvli(3, 1, 0x10));
    memory.write32(16, vector_rr(0x00, 1, 2, 1, 3));
    memory.write32(20, vle32(4, 4));
    memory.write32(24, vse32(4, 5));
    memory.write32(28, 0x00100073U);
    memory.write32(32, 100U); memory.write32(36, 200U);
    memory.write32(40, 300U); memory.write32(44, 400U);
    processor.run(100);

    const auto sum = processor.vector_unit().read(3);
    if (processor.vector_unit().vl() != 4U) return 1;
    if (sum != std::array<u32, 4>{11U, 22U, 33U, 44U}) return 2;
    const auto loaded = processor.vector_unit().read(4);
    if (loaded != std::array<u32, 4>{100U, 200U, 300U, 400U}) return 3;
    if (memory.read32(64) != 100U || memory.read32(68) != 200U ||
        memory.read32(72) != 300U || memory.read32(76) != 400U) return 4;

    // Unsupported SEW configurations set vill and force vl=0.
    memory::Memory invalid_memory(32);
    invalid_memory.write32(0, 0x00100073U);
    cpu::CPU invalid(invalid_memory);
    if (invalid.vector_unit().configure(4, 0x00) != 0U) return 5;
    if (!invalid.vector_unit().vill()) return 6;

    std::cout << "RVV bounded e32 subset tests passed.\n";
    return 0;
}
