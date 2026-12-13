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
                                       unsigned vs1, unsigned vd, unsigned funct3 = 0) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((vs1 & 31U) << 15U) |
        ((funct3 & 7U) << 12U) | ((vd & 31U) << 7U) | 0x57U;
}
[[nodiscard]] constexpr u32 vector_vx(unsigned funct6, unsigned vm, unsigned vs2,
                                      unsigned rs1, unsigned vd, unsigned funct3 = 4) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((rs1 & 31U) << 15U) |
        ((funct3 & 7U) << 12U) | ((vd & 31U) << 7U) | 0x57U;
}
[[nodiscard]] constexpr u32 vle32(unsigned vd, unsigned rs1, unsigned vm = 1) {
    return ((vm & 1U) << 25U) | ((rs1 & 31U) << 15U) |
        (6U << 12U) | ((vd & 31U) << 7U) | 0x07U;
}
[[nodiscard]] constexpr u32 vse32(unsigned vs3, unsigned rs1, unsigned vm = 1) {
    return ((vm & 1U) << 25U) | ((rs1 & 31U) << 15U) |
        (6U << 12U) | ((vs3 & 31U) << 7U) | 0x27U;
}
}
[[nodiscard]] constexpr u32 vector_vi(unsigned funct6, unsigned vm, unsigned vs2,
                                      unsigned imm, unsigned vd) {
    return ((funct6 & 0x3FU) << 26U) | ((vm & 1U) << 25U) |
        ((vs2 & 31U) << 20U) | ((imm & 31U) << 15U) |
        (3U << 12U) | ((vd & 31U) << 7U) | 0x57U;
}
[[nodiscard]] constexpr u32 strided_vle32(unsigned vd, unsigned stride, unsigned base) {
    return (2U << 26U) | (1U << 25U) | ((stride & 31U) << 20U) |
        ((base & 31U) << 15U) | (6U << 12U) | ((vd & 31U) << 7U) | 0x07U;
}
[[nodiscard]] constexpr u32 strided_vse32(unsigned vs3, unsigned stride, unsigned base) {
    return (2U << 26U) | (1U << 25U) | ((stride & 31U) << 20U) |
        ((base & 31U) << 15U) | (6U << 12U) | ((vs3 & 31U) << 7U) | 0x27U;
}
[[nodiscard]] constexpr u32 encode_csr(unsigned csr, unsigned rs1, unsigned funct3, unsigned rd) {
    return ((csr & 0xFFFU) << 20U) | ((rs1 & 31U) << 15U) |
        ((funct3 & 7U) << 12U) | ((rd & 31U) << 7U) | 0x73U;
}

int main() {
    using namespace rvlabs;
    const auto fail = [](int code) { std::cerr << "RVV regression failed at check " << code << '\\n'; return code; };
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
    if (processor.vector_unit().vl() != 4U) return fail(1);
    if (sum != std::array<u32, 4>{11U, 22U, 33U, 44U}) return fail(2);
    const auto loaded = processor.vector_unit().read(4);
    if (loaded != std::array<u32, 4>{100U, 200U, 300U, 400U}) return fail(3);
    if (memory.read32(64) != 100U || memory.read32(68) != 200U ||
        memory.read32(72) != 300U || memory.read32(76) != 400U) return fail(4);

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
    if (scalar_processor.vector_unit().read(4) != std::array<u32, 4>{4U, 5U, 6U, 7U}) return fail(10);
    if (scalar_processor.vector_unit().read(5) != std::array<u32, 4>{7U, 6U, 5U, 4U}) return fail(11);
    if (scalar_processor.vector_unit().read(6) != std::array<u32, 4>{0xFFFF'FFFEU, 0xFFFF'FFFFU, 0U, 1U}) return fail(12);

    // VSETIVLI takes AVL from its five-bit immediate; VSETVL reads vtype
    // from an integer register. Both select the same bounded e32 geometry.
    memory::Memory immediate_config_memory(64);
    immediate_config_memory.write32(0, vsetivli(3, 4, 0x10));
    immediate_config_memory.write32(4, 0x00100073U);
    cpu::CPU immediate_config(immediate_config_memory);
    immediate_config.run(4);
    if (immediate_config.vector_unit().vl() != 4U || immediate_config.vector_unit().vill()) return fail(13);

    memory::Memory register_config_memory(64);
    register_config_memory.write32(0, 0x00400093U); // ADDI x1,x0,4
    register_config_memory.write32(4, 0x01000113U); // ADDI x2,x0,16 (e32 vtype)
    register_config_memory.write32(8, vsetvl(3, 1, 2));
    register_config_memory.write32(12, 0x00100073U);
    cpu::CPU register_config(register_config_memory);
    register_config.run(8);
    if (register_config.vector_unit().vl() != 4U || register_config.vector_unit().vill()) return fail(14);

    // Unsupported SEW configurations set vill and force vl=0.
    memory::Memory invalid_memory(32);
    invalid_memory.write32(0, 0x00100073U);
    cpu::CPU invalid(invalid_memory);
    if (invalid.vector_unit().configure(4, 0x00) != 0U) return fail(5);
    if (!invalid.vector_unit().vill()) return fail(6);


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
    if (vector_reader.vector_unit().read(4) != std::array<u32, 4>{7U, 8U, 9U, 10U}) return fail(7);
    if (coherent.read32(1, 64) != 7U || coherent.read32(1, 76) != 10U) return fail(8);
    if (coherent.statistics(0).writes == 0 || coherent.statistics(1).reads == 0) return fail(9);

    // Expanded integer-vector operations: min, shifts, immediate arithmetic,
    // packed mask comparisons, and the distinct OPMVV multiply encoding.
    memory::Memory arithmetic_memory(128);
    arithmetic_memory.write32(0, 0x00400093U); // ADDI x1,x0,4
    arithmetic_memory.write32(4, vsetvli(3, 1, 0x10));
    arithmetic_memory.write32(8, vector_rr(0x04, 1, 2, 1, 4));       // VMINU.VV
    arithmetic_memory.write32(12, vector_rr(0x25, 1, 2, 1, 5));      // VSLL.VV
    arithmetic_memory.write32(16, vector_vi(0x00, 1, 1, 1, 6));      // VADD.VI
    arithmetic_memory.write32(20, vector_rr(0x1A, 1, 2, 1, 7));      // VMSLTU.VV
    arithmetic_memory.write32(24, vector_rr(0x25, 1, 2, 1, 8, 2));   // VMUL.VV
    arithmetic_memory.write32(28, vector_vx(0x25, 1, 1, 1, 9, 6));   // VMUL.VX
    arithmetic_memory.write32(32, 0x00100073U);
    cpu::CPU arithmetic_cpu(arithmetic_memory);
    arithmetic_cpu.vector_unit().write(1, {1U, 9U, 3U, 4U});
    arithmetic_cpu.vector_unit().write(2, {2U, 5U, 4U, 8U});
    arithmetic_cpu.run(40);
    if (arithmetic_cpu.vector_unit().read(4) != std::array<u32, 4>{1U, 5U, 3U, 4U}) return fail(15);
    if (arithmetic_cpu.vector_unit().read(5) != std::array<u32, 4>{4U, 2560U, 32U, 128U}) return fail(16);
    if (arithmetic_cpu.vector_unit().read(6) != std::array<u32, 4>{2U, 10U, 4U, 5U}) return fail(17);
    if (arithmetic_cpu.vector_unit().read(7)[0] != 2U) return fail(18);
    if (arithmetic_cpu.vector_unit().read(8) != std::array<u32, 4>{2U, 45U, 12U, 32U}) return fail(19);
    if (arithmetic_cpu.vector_unit().read(9) != std::array<u32, 4>{4U, 36U, 12U, 16U}) return fail(20);

    // Vector CSRs expose vstart/vl/vtype/vlenb. A nonzero vstart resumes
    // execution at that element and is cleared after successful completion.
    memory::Memory restart_memory(128);
    restart_memory.write32(0, 0x00400093U); // AVL=4
    restart_memory.write32(4, vsetvli(3, 1, 0x10));
    restart_memory.write32(8, 0x00200113U); // x2=2
    restart_memory.write32(12, encode_csr(0x008, 2, 1, 0)); // CSRRW x0,vstart,x2
    restart_memory.write32(16, vector_rr(0x00, 1, 2, 1, 3));
    restart_memory.write32(20, encode_csr(0xC20, 0, 2, 5)); // read vl
    restart_memory.write32(24, encode_csr(0xC21, 0, 2, 6)); // read vtype
    restart_memory.write32(28, encode_csr(0xC22, 0, 2, 7)); // read vlenb
    restart_memory.write32(32, encode_csr(0x008, 0, 2, 8)); // read vstart
    restart_memory.write32(36, 0x00100073U);
    cpu::CPU restart_cpu(restart_memory);
    restart_cpu.vector_unit().write(1, {1U, 2U, 3U, 4U});
    restart_cpu.vector_unit().write(2, {10U, 20U, 30U, 40U});
    restart_cpu.vector_unit().write(3, {100U, 200U, 300U, 400U});
    restart_cpu.run(50);
    if (restart_cpu.vector_unit().read(3) != std::array<u32, 4>{100U, 200U, 33U, 44U}) return fail(21);
    if (restart_cpu.registers().read(5) != 4U || restart_cpu.registers().read(6) != 0x10U) return fail(22);
    if (restart_cpu.registers().read(7) != 16U || restart_cpu.registers().read(8) != 0U) return fail(23);

    // Tail-agnostic policy fills inactive elements above vl with ones.
    memory::Memory tail_memory(64);
    tail_memory.write32(0, 0x00200093U); // AVL=2
    tail_memory.write32(4, vsetvli(3, 1, 0x50)); // e32, tail agnostic
    tail_memory.write32(8, vector_rr(0x00, 1, 2, 1, 3));
    tail_memory.write32(12, 0x00100073U);
    cpu::CPU tail_cpu(tail_memory);
    tail_cpu.vector_unit().write(1, {1U, 2U, 3U, 4U});
    tail_cpu.vector_unit().write(2, {10U, 20U, 30U, 40U});
    tail_cpu.vector_unit().write(3, {100U, 200U, 300U, 400U});
    tail_cpu.run(20);
    if (tail_cpu.vector_unit().read(3) != std::array<u32, 4>{11U, 22U, 0xFFFF'FFFFU, 0xFFFF'FFFFU}) return fail(26);

    // Strided e32 loads and stores use signed byte strides and preserve
    // element order through the core's coherent-memory-aware callbacks.
    memory::Memory strided_memory(256);
    strided_memory.write32(64, 11U); strided_memory.write32(72, 22U);
    strided_memory.write32(80, 33U); strided_memory.write32(88, 44U);
    strided_memory.write32(0, 0x00400093U);   // AVL=4
    strided_memory.write32(4, 0x04000113U);   // base=64
    strided_memory.write32(8, 0x00800193U);   // stride=8
    strided_memory.write32(12, 0x08000213U);  // destination base=128
    strided_memory.write32(16, vsetvli(3, 1, 0x10));
    strided_memory.write32(20, strided_vle32(4, 3, 2));
    strided_memory.write32(24, strided_vse32(4, 3, 4));
    strided_memory.write32(28, 0x00100073U);
    cpu::CPU strided_cpu(strided_memory);
    strided_cpu.run(50);
    if (strided_cpu.vector_unit().read(4) != std::array<u32, 4>{11U, 22U, 33U, 44U}) return fail(24);
    if (strided_memory.read32(128) != 11U || strided_memory.read32(136) != 22U ||
        strided_memory.read32(144) != 33U || strided_memory.read32(152) != 44U) return fail(25);

    std::cout << "RVV bounded e32 subset tests passed.\n";
    return 0;
}
