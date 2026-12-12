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
[[nodiscard]] constexpr u32 vsetivli(unsigned rd, unsigned avl, unsigned vtype) {
    return (3U << 30U) | ((vtype & 0x3FFU) << 20U) |
        ((avl & 31U) << 15U) | (7U << 12U) | ((rd & 31U) << 7U) | 0x57U;
}
[[nodiscard]] constexpr u32 vsetvl(unsigned rd, unsigned rs1, unsigned rs2) {
    return (0x40U << 25U) | ((rs2 & 31U) << 20U) |
        ((rs1 & 31U) << 15U) | (7U << 12U) | ((rd & 31U) << 7U) | 0x57U;
}
[[nodiscard]] constexpr u32 vector_rr(unsigned funct6, unsigned vm, unsigned vs2,
                                       unsigned vs1, unsigned vd) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((vs1 & 31U) << 15U) |
        ((vd & 31U) << 7U) | 0x57U;
}
[[nodiscard]] constexpr u32 vector_vx(unsigned funct6, unsigned vm, unsigned vs2,
                                      unsigned rs1, unsigned vd) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((rs1 & 31U) << 15U) |
        (4U << 12U) | ((vd & 31U) << 7U) | 0x57U;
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
    cpu::CPU processor(memory);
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

    // Vector-scalar arithmetic uses the scalar integer register as vs1.
    memory::Memory scalar_memory(128);
    scalar_memory.write32(0, 0x00300093U); // ADDI x1,x0,3
    scalar_memory.write32(4, 0x00400113U); // ADDI x2,x0,4
    scalar_memory.write32(8, vsetvli(3, 2, 0x10));
    scalar_memory.write32(12, vector_vx(0x00, 1, 1, 1, 4)); // VADD.VX v4,v1,x1
    scalar_memory.write32(16, vector_vx(0x0B, 1, 4, 1, 5)); // VXOR.VX v5,v4,x1
    scalar_memory.write32(20, vector_vx(0x02, 1, 1, 1, 6)); // VSUB.VX v6,v1,x1
    scalar_memory.write32(24, 0x00100073U);
    cpu::CPU scalar_processor(scalar_memory);
    scalar_processor.vector_unit().write(1, {1U, 2U, 3U, 4U});
    scalar_processor.run(20);
    if (scalar_processor.vector_unit().read(4) != std::array<u32, 4>{4U, 5U, 6U, 7U}) return 10;
    if (scalar_processor.vector_unit().read(5) != std::array<u32, 4>{7U, 6U, 5U, 4U}) return 11;
    if (scalar_processor.vector_unit().read(6) != std::array<u32, 4>{0xFFFF'FFFEU, 0xFFFF'FFFFU, 0U, 1U}) return 12;

    // VSETIVLI takes AVL from its five-bit immediate; VSETVL reads vtype
    // from an integer register. Both select the same bounded e32 geometry.
    memory::Memory immediate_config_memory(64);
    immediate_config_memory.write32(0, vsetivli(3, 4, 0x10));
    immediate_config_memory.write32(4, 0x00100073U);
    cpu::CPU immediate_config(immediate_config_memory);
    immediate_config.run(4);
    if (immediate_config.vector_unit().vl() != 4U || immediate_config.vector_unit().vill()) return 13;

    memory::Memory register_config_memory(64);
    register_config_memory.write32(0, 0x00400093U); // ADDI x1,x0,4
    register_config_memory.write32(4, 0x01000113U); // ADDI x2,x0,16 (e32 vtype)
    register_config_memory.write32(8, vsetvl(3, 1, 2));
    register_config_memory.write32(12, 0x00100073U);
    cpu::CPU register_config(register_config_memory);
    register_config.run(8);
    if (register_config.vector_unit().vl() != 4U || register_config.vector_unit().vill()) return 14;

    // Unsupported SEW configurations set vill and force vl=0.
    memory::Memory invalid_memory(32);
    invalid_memory.write32(0, 0x00100073U);
    cpu::CPU invalid(invalid_memory);
    if (invalid.vector_unit().configure(4, 0x00) != 0U) return 5;
    if (!invalid.vector_unit().vill()) return 6;


    // Vector memory operations on an attached core must participate in the
    // shared coherent-memory protocol, not bypass it through backing memory.
    memory::Memory coherent_backing(256);
    memory::CoherentMemory coherent(coherent_backing, 2);
    cpu::CPU vector_writer(coherent_backing, coherent, 0);
    cpu::CPU vector_reader(coherent_backing, coherent, 1);
    vector_writer.vector_unit().write(1, {7U, 8U, 9U, 10U});
    coherent_backing.write32(0, 0x00400093U);  // ADDI x1,x0,4
    coherent_backing.write32(4, 0x04000113U);  // ADDI x2,x0,64
    coherent_backing.write32(8, vsetvli(3, 1, 0x10));
    coherent_backing.write32(12, vse32(1, 2));
    coherent_backing.write32(16, 0x00100073U);
    vector_writer.run(20);
    coherent_backing.write32(32, 0x00400093U);
    coherent_backing.write32(36, 0x04000113U);
    coherent_backing.write32(40, vsetvli(3, 1, 0x10));
    coherent_backing.write32(44, vle32(4, 2));
    coherent_backing.write32(48, 0x00100073U);
    vector_reader.set_pc(32);
    vector_reader.run(20);
    if (vector_reader.vector_unit().read(4) != std::array<u32, 4>{7U, 8U, 9U, 10U}) return 7;
    if (coherent.read32(1, 64) != 7U || coherent.read32(1, 76) != 10U) return 8;
    if (coherent.statistics(0).writes == 0 || coherent.statistics(1).reads == 0) return 9;

    std::cout << "RVV bounded e32 subset tests passed.\n";
    return 0;
}
