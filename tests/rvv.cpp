#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>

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
[[nodiscard]] constexpr u32 vector_load(unsigned width, unsigned vd, unsigned base,
                                         unsigned mop = 0, unsigned stride = 0) {
    return ((mop & 3U) << 26U) | (1U << 25U) | ((stride & 31U) << 20U) |
        ((base & 31U) << 15U) | ((width & 7U) << 12U) |
        ((vd & 31U) << 7U) | 0x07U;
}
[[nodiscard]] constexpr u32 vector_store(unsigned width, unsigned vs3, unsigned base,
                                          unsigned mop = 0, unsigned stride = 0) {
    return ((mop & 3U) << 26U) | (1U << 25U) | ((stride & 31U) << 20U) |
        ((base & 31U) << 15U) | ((width & 7U) << 12U) |
        ((vs3 & 31U) << 7U) | 0x27U;
}

int main() {
    using namespace rvlabs;
    const auto fail = [](int code) { std::cerr << "RVV regression failed at check " << code << "\n"; return code; };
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

    // Reserved LMUL configurations set vill and force vl=0.
    memory::Memory invalid_memory(32);
    invalid_memory.write32(0, 0x00100073U);
    cpu::CPU invalid(invalid_memory);
    if (invalid.vector_unit().configure(4, 0x04) != 0U) return fail(5);
    if (!invalid.vector_unit().vill()) return fail(6);


    // SEW is selected by VTYPE and packs elements little-endian in each register.
    cpu::RVVUnit narrow;
    if (narrow.configure(16, 0x00) != 16U || narrow.sew_bits() != 8U) return fail(57);
    narrow.write(1, {0x04030201U, 0x08070605U, 0x0C0B0A09U, 0x100F0E0DU});
    narrow.write(2, {0x01010101U, 0x01010101U, 0x01010101U, 0x01010101U});
    narrow.execute(cpu::RVVUnit::Operation::Add, 3, 2, 1, true);
    if (narrow.read(3) != std::array<u32, 4>{0x05040302U, 0x09080706U,
            0x0D0C0B0AU, 0x11100F0EU}) return fail(58);

    cpu::RVVUnit halfwords;
    if (halfwords.configure(8, 0x08) != 8U || halfwords.sew_bits() != 16U) return fail(59);
    halfwords.write(1, {0x00040003U, 0x00020001U, 0x00080007U, 0x00060005U});
    halfwords.write(2, {0x000A000AU, 0x000A000AU, 0x000A000AU, 0x000A000AU});
    halfwords.execute(cpu::RVVUnit::Operation::Add, 3, 2, 1, true);
    if (halfwords.read(3) != std::array<u32, 4>{0x000E000DU, 0x000C000BU,
            0x00120011U, 0x0010000FU}) return fail(60);

    cpu::RVVUnit doublewords;
    if (doublewords.configure(2, 0x18) != 2U || doublewords.sew_bits() != 64U) return fail(61);
    doublewords.write_element(1, 0, 0xFFFF'FFFF'FFFF'FFFFULL);
    doublewords.write_element(1, 1, 0x7FFF'FFFF'FFFF'FFFFULL);
    doublewords.write_element(2, 0, 1U);
    doublewords.write_element(2, 1, 1U);
    doublewords.execute(cpu::RVVUnit::Operation::Add, 3, 2, 1, true);
    if (doublewords.read_element(3, 0) != 0U ||
        doublewords.read_element(3, 1) != 0x8000'0000'0000'0000ULL) return fail(62);

    cpu::RVVUnit fractional;
    if (fractional.configure(99, 0x07) != 8U || fractional.vlmax() != 8U) return fail(63);

    // Instruction-level vector loads/stores cover the supported element widths.
    memory::Memory byte_memory(256);
    for (u32 i = 0; i < 16U; ++i) byte_memory.write8(64U + i, static_cast<u8>(i + 1U));
    byte_memory.write32(0, 0x01000093U); // AVL=16
    byte_memory.write32(4, 0x04000113U); // x2=64
    byte_memory.write32(8, 0x06000193U); // x3=96
    byte_memory.write32(12, vsetvli(0, 1, 0x00)); // e8,m1
    byte_memory.write32(16, vector_load(0, 4, 2));
    byte_memory.write32(20, vector_store(0, 4, 3));
    byte_memory.write32(24, 0x00100073U);
    cpu::CPU byte_cpu(byte_memory);
    byte_cpu.run(20);
    if (byte_cpu.vector_unit().read(4) != std::array<u32, 4>{
            0x04030201U, 0x08070605U, 0x0C0B0A09U, 0x100F0E0DU}) return fail(64);
    for (u32 i = 0; i < 16U; ++i)
        if (byte_memory.read8(96U + i) != static_cast<u8>(i + 1U)) return fail(65);

    memory::Memory half_memory(256);
    for (u32 i = 0; i < 8U; ++i) half_memory.write16(64U + i * 2U, static_cast<u16>(0x1200U + i));
    half_memory.write32(0, 0x00800093U); // AVL=8
    half_memory.write32(4, 0x04000113U);
    half_memory.write32(8, 0x06000193U);
    half_memory.write32(12, vsetvli(0, 1, 0x08)); // e16,m1
    half_memory.write32(16, vector_load(5, 4, 2));
    half_memory.write32(20, vector_store(5, 4, 3));
    half_memory.write32(24, 0x00100073U);
    cpu::CPU half_cpu(half_memory);
    half_cpu.run(20);
    for (u32 i = 0; i < 8U; ++i)
        if (half_memory.read16(96U + i * 2U) != static_cast<u16>(0x1200U + i)) return fail(66);

    memory::Memory double_memory(256);
    double_memory.write64(64, 0x0123456789ABCDEFULL);
    double_memory.write64(72, 0xFEDCBA9876543210ULL);
    double_memory.write32(0, 0x00200093U); // AVL=2
    double_memory.write32(4, 0x04000113U);
    double_memory.write32(8, 0x06000193U);
    double_memory.write32(12, vsetvli(0, 1, 0x18)); // e64,m1
    double_memory.write32(16, vector_load(7, 4, 2));
    double_memory.write32(20, vector_store(7, 4, 3));
    double_memory.write32(24, 0x00100073U);
    cpu::CPU double_cpu(double_memory);
    double_cpu.run(20);
    if (double_memory.read64(96) != 0x0123456789ABCDEFULL ||
        double_memory.read64(104) != 0xFEDCBA9876543210ULL) return fail(67);

    // Mask load/store transfers ceil(vl/8) packed bytes; tail bits are agnostic.
    memory::Memory mask_mem_memory(128);
    mask_mem_memory.write32(0, 0x00900093U); // AVL=9
    mask_mem_memory.write32(4, 0x04000113U); // x2=64
    mask_mem_memory.write32(8, 0x06000193U); // x3=96
    mask_mem_memory.write32(12, vsetvli(0, 1, 0x00)); // e8,m1 => vl=9
    mask_mem_memory.write32(16, vector_load(0, 4, 2, 0, 11)); // vlm.v v4,(x2)
    mask_mem_memory.write32(20, vector_store(0, 4, 3, 0, 11)); // vsm.v v4,(x3)
    mask_mem_memory.write32(24, 0x00100073U);
    mask_mem_memory.write8(64, 0xB2U);
    mask_mem_memory.write8(65, 0x01U);
    cpu::CPU mask_mem_cpu(mask_mem_memory);
    mask_mem_cpu.run(30);
    if (mask_mem_cpu.vector_unit().read(4)[0] != 0xFFFFFFB2U) return fail(126);
    if (mask_mem_memory.read8(96) != 0xB2U || mask_mem_memory.read8(97) != 0xFFU) return fail(127);

    // Whole-register transfers ignore vl/vtype and transfer all physical bytes.
    memory::Memory whole_memory(128);
    whole_memory.write32(0, 0x04000113U); // x2=64
    whole_memory.write32(4, 0x06000193U); // x3=96
    whole_memory.write32(8, vsetvli(0, 0, 0x00)); // vl=VLMAX, not used by whole transfers
    // nf=1 => two registers; lumop/sumop=8, EEW=32.
    whole_memory.write32(12, (1U << 29U) | (1U << 25U) | (8U << 20U) |
        (2U << 15U) | (6U << 12U) | (8U << 7U) | 0x07U);
    whole_memory.write32(16, (1U << 29U) | (1U << 25U) | (8U << 20U) |
        (3U << 15U) | (6U << 12U) | (8U << 7U) | 0x27U);
    whole_memory.write32(20, 0x00100073U);
    for (u32 i = 0; i < 8U; ++i) whole_memory.write32(64U + i * 4U, 0x100U + i);
    cpu::CPU whole_cpu(whole_memory);
    whole_cpu.run(30);
    if (whole_cpu.vector_unit().read(8) != std::array<u32, 4>{0x100U, 0x101U, 0x102U, 0x103U}) return fail(128);
    if (whole_cpu.vector_unit().read(9) != std::array<u32, 4>{0x104U, 0x105U, 0x106U, 0x107U}) return fail(129);
    for (u32 i = 0; i < 8U; ++i)
        if (whole_memory.read32(96U + i * 4U) != 0x100U + i) return fail(130);

    // Fault-only-first suppresses a fault at a nonzero active element and trims vl.
    memory::Memory fof_memory(88);
    fof_memory.write32(0, 0x00400093U); // AVL=4
    fof_memory.write32(4, 0x05000113U); // x2=80
    fof_memory.write32(8, vsetvli(0, 1, 0x10)); // e32,m1
    fof_memory.write32(12, (1U << 25U) | (16U << 20U) | (2U << 15U) |
        (6U << 12U) | (4U << 7U) | 0x07U); // vle32ff.v
    fof_memory.write32(16, 0x00100073U);
    fof_memory.write32(80, 11U);
    fof_memory.write32(84, 22U);
    cpu::CPU fof_cpu(fof_memory);
    fof_cpu.run(20);
    if (fof_cpu.vector_unit().vl() != 2U ||
        fof_cpu.vector_unit().read(4) != std::array<u32, 4>{11U, 22U, 0U, 0U}) return fail(131);

    // Indexed memory uses an independent EEW for byte offsets. Data is e32,
    // index elements are e16, and the resulting index EMUL is mf2.
    memory::Memory indexed_memory(256);
    indexed_memory.write32(0, 0x00400093U); // AVL=4
    indexed_memory.write32(4, 0x04000113U); // x2=64
    indexed_memory.write32(8, vsetvli(0, 1, 0x10)); // e32,m1
    indexed_memory.write32(12, vector_load(5, 4, 2, 1, 3)); // vluxei16.v v4,(x2),v3
    indexed_memory.write32(16, vector_load(5, 6, 2, 3, 3)); // vloxei16.v v6,(x2),v3
    indexed_memory.write32(20, vector_store(5, 5, 2, 1, 3)); // vsuxei16.v v5,(x2),v3
    indexed_memory.write32(24, 0x00100073U);
    indexed_memory.write32(64, 10U);
    indexed_memory.write32(68, 20U);
    indexed_memory.write32(72, 30U);
    indexed_memory.write32(76, 40U);
    cpu::CPU indexed_cpu(indexed_memory);
    indexed_cpu.vector_unit().write(3, {0x00080000U, 0x0004000CU, 0U, 0U}); // u16 offsets 0,8,12,4
    indexed_cpu.vector_unit().write(5, {101U, 202U, 303U, 404U});
    indexed_cpu.run(30);
    if (indexed_cpu.vector_unit().read(4) != std::array<u32, 4>{10U, 30U, 40U, 20U}) return fail(123);
    if (indexed_cpu.vector_unit().read(6) != std::array<u32, 4>{10U, 30U, 40U, 20U}) return fail(124);
    if (indexed_memory.read32(64) != 101U || indexed_memory.read32(72) != 202U ||
        indexed_memory.read32(76) != 303U || indexed_memory.read32(68) != 404U) return fail(125);

    // Strided e16 load preserves lane order and the signed byte stride.
    memory::Memory narrow_stride_memory(256);
    narrow_stride_memory.write16(64, 0x1111U);
    narrow_stride_memory.write16(68, 0x2222U);
    narrow_stride_memory.write16(72, 0x3333U);
    narrow_stride_memory.write16(76, 0x4444U);
    narrow_stride_memory.write32(0, 0x00400093U); // AVL=4
    narrow_stride_memory.write32(4, 0x04000113U); // base=64
    narrow_stride_memory.write32(8, 0x00400193U); // stride=4
    narrow_stride_memory.write32(12, 0x06000293U); // output base=96
    narrow_stride_memory.write32(16, vsetvli(0, 1, 0x08));
    narrow_stride_memory.write32(20, vector_load(5, 4, 2, 2, 3));
    narrow_stride_memory.write32(24, vector_store(5, 4, 5));
    narrow_stride_memory.write32(28, 0x00100073U);
    cpu::CPU narrow_stride_cpu(narrow_stride_memory);
    narrow_stride_cpu.run(20);
    if (narrow_stride_memory.read16(96) != 0x1111U ||
        narrow_stride_memory.read16(98) != 0x2222U ||
        narrow_stride_memory.read16(100) != 0x3333U ||
        narrow_stride_memory.read16(102) != 0x4444U) return fail(68);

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
    strided_memory.write32(16, vsetvli(0, 1, 0x10));
    strided_memory.write32(20, strided_vle32(4, 3, 2));
    strided_memory.write32(24, strided_vse32(4, 3, 4));
    strided_memory.write32(28, 0x00100073U);
    cpu::CPU strided_cpu(strided_memory);
    strided_cpu.run(50);
    if (strided_cpu.vector_unit().read(4) != std::array<u32, 4>{11U, 22U, 33U, 44U}) return fail(24);
    if (strided_memory.read32(128) != 11U || strided_memory.read32(136) != 22U ||
        strided_memory.read32(144) != 33U || strided_memory.read32(152) != 44U) return fail(25);


    // Instruction-level matrix for the implemented RVV integer e32 subset:
    // VV arithmetic/logic/min-max/shifts, packed comparisons, VX and VI forms.
    memory::Memory matrix_memory(256);
    matrix_memory.write32(0, 0x00400093U); // AVL=4
    matrix_memory.write32(4, vsetvli(3, 1, 0x10));
    matrix_memory.write32(8, vector_rr(0x02, 1, 2, 1, 5));  // VSUB.VV
    matrix_memory.write32(12, vector_rr(0x09, 1, 2, 1, 6)); // VAND.VV
    matrix_memory.write32(16, vector_rr(0x0A, 1, 2, 1, 7)); // VOR.VV
    matrix_memory.write32(20, vector_rr(0x0B, 1, 2, 1, 8)); // VXOR.VV
    matrix_memory.write32(24, vector_rr(0x05, 1, 2, 1, 9)); // VMIN.VV
    matrix_memory.write32(28, vector_rr(0x07, 1, 2, 1, 10)); // VMAX.VV
    matrix_memory.write32(32, vector_rr(0x06, 1, 2, 1, 11)); // VMAXU.VV
    matrix_memory.write32(36, vector_rr(0x28, 1, 2, 1, 12)); // VSRL.VV
    matrix_memory.write32(40, vector_rr(0x29, 1, 2, 1, 13)); // VSRA.VV
    matrix_memory.write32(44, vector_rr(0x18, 1, 2, 1, 14)); // VMSEQ.VV
    matrix_memory.write32(48, vector_rr(0x19, 1, 2, 1, 15)); // VMSNE.VV
    matrix_memory.write32(52, vector_rr(0x1C, 1, 2, 1, 16)); // VMSLEU.VV
    matrix_memory.write32(56, vector_rr(0x1E, 1, 2, 1, 17)); // VMSGTU.VV
    matrix_memory.write32(60, vector_vi(0x03, 1, 1, 3, 18)); // VRSUB.VI
    matrix_memory.write32(64, vector_vi(0x09, 1, 1, 3, 19)); // VAND.VI
    matrix_memory.write32(68, vector_vi(0x0A, 1, 1, 3, 20)); // VOR.VI
    matrix_memory.write32(72, vector_vi(0x0B, 1, 1, 3, 21)); // VXOR.VI
    matrix_memory.write32(76, vector_vi(0x25, 1, 1, 1, 22)); // VSLL.VI
    matrix_memory.write32(80, vector_vi(0x28, 1, 1, 1, 23)); // VSRL.VI
    matrix_memory.write32(84, vector_vx(0x04, 1, 2, 1, 24)); // VMINU.VX
    matrix_memory.write32(88, vector_vx(0x06, 1, 2, 1, 25)); // VMAXU.VX
    matrix_memory.write32(92, vector_vx(0x25, 1, 1, 1, 26)); // VSLL.VX
    matrix_memory.write32(96, vector_vx(0x28, 1, 2, 1, 27)); // VSRL.VX
    matrix_memory.write32(100, 0x00100073U);
    cpu::CPU matrix_cpu(matrix_memory);
    matrix_cpu.vector_unit().write(1, {1U, 2U, 3U, 4U});
    matrix_cpu.vector_unit().write(2, {10U, 20U, 30U, 40U});
    matrix_cpu.run(100);
    if (matrix_cpu.vector_unit().read(5) != std::array<u32, 4>{9U, 18U, 27U, 36U}) return fail(30);
    if (matrix_cpu.vector_unit().read(6) != std::array<u32, 4>{0U, 0U, 2U, 0U}) return fail(31);
    if (matrix_cpu.vector_unit().read(7) != std::array<u32, 4>{11U, 22U, 31U, 44U}) return fail(32);
    if (matrix_cpu.vector_unit().read(8) != std::array<u32, 4>{11U, 22U, 29U, 44U}) return fail(33);
    if (matrix_cpu.vector_unit().read(9) != std::array<u32, 4>{1U, 2U, 3U, 4U}) return fail(34);
    if (matrix_cpu.vector_unit().read(10) != std::array<u32, 4>{10U, 20U, 30U, 40U}) return fail(35);
    if (matrix_cpu.vector_unit().read(11) != std::array<u32, 4>{10U, 20U, 30U, 40U}) return fail(36);
    if (matrix_cpu.vector_unit().read(12) != std::array<u32, 4>{5U, 5U, 3U, 2U}) return fail(37);
    if (matrix_cpu.vector_unit().read(13) != std::array<u32, 4>{5U, 5U, 3U, 2U}) return fail(38);
    if (matrix_cpu.vector_unit().read(14)[0] != 0U || matrix_cpu.vector_unit().read(15)[0] != 15U) return fail(39);
    if (matrix_cpu.vector_unit().read(16)[0] != 0U || matrix_cpu.vector_unit().read(17)[0] != 15U) return fail(40);
    if (matrix_cpu.vector_unit().read(18) != std::array<u32, 4>{2U, 1U, 0U, 0xFFFFFFFFU}) return fail(41);
    if (matrix_cpu.vector_unit().read(19) != std::array<u32, 4>{1U, 2U, 3U, 0U}) return fail(42);
    if (matrix_cpu.vector_unit().read(20) != std::array<u32, 4>{3U, 3U, 3U, 7U}) return fail(43);
    if (matrix_cpu.vector_unit().read(21) != std::array<u32, 4>{2U, 1U, 0U, 7U}) return fail(44);
    if (matrix_cpu.vector_unit().read(22) != std::array<u32, 4>{2U, 4U, 6U, 8U}) return fail(45);
    if (matrix_cpu.vector_unit().read(23) != std::array<u32, 4>{0U, 1U, 1U, 2U}) return fail(46);
    if (matrix_cpu.vector_unit().read(24) != std::array<u32, 4>{4U, 4U, 4U, 4U}) return fail(47);
    if (matrix_cpu.vector_unit().read(25) != std::array<u32, 4>{10U, 20U, 30U, 40U}) return fail(48);
    if (matrix_cpu.vector_unit().read(26) != std::array<u32, 4>{16U, 32U, 48U, 64U}) return fail(49);
    if (matrix_cpu.vector_unit().read(27) != std::array<u32, 4>{0U, 1U, 1U, 2U}) return fail(50);

    // v0 supplies the mask; vma=1 writes ones to masked-off destination lanes.
    memory::Memory masked_memory(64);
    masked_memory.write32(0, 0x00400093U);
    masked_memory.write32(4, vsetvli(3, 1, 0x90)); // e32, mask agnostic
    masked_memory.write32(8, vector_rr(0x00, 0, 2, 1, 4)); // masked VADD.VV
    masked_memory.write32(12, 0x00100073U);
    cpu::CPU masked_cpu(masked_memory);
    masked_cpu.vector_unit().write(0, {0b0101U, 0U, 0U, 0U});
    masked_cpu.vector_unit().write(1, {1U, 2U, 3U, 4U});
    masked_cpu.vector_unit().write(2, {10U, 20U, 30U, 40U});
    masked_cpu.run(20);
    if (masked_cpu.vector_unit().read(4) !=
        std::array<u32, 4>{11U, 0xFFFFFFFFU, 33U, 0xFFFFFFFFU}) return fail(51);

    // Restartable stores preserve already-completed active elements.
    cpu::RVVUnit restart_store;
    (void)restart_store.configure(4, 0x10);
    restart_store.write(6, {101U, 202U, 303U, 404U});
    std::array<u32, 4> restart_store_data{};
    bool inject_store_fault = true;
    try {
        restart_store.store32_strided(6, 0, 1,
            [](address_t) -> u32 { return 0U; },
            [&restart_store_data, &inject_store_fault](address_t address, u32 value) {
                if (address == 2U && inject_store_fault)
                    throw std::runtime_error("injected vector store fault");
                restart_store_data[static_cast<std::size_t>(address)] = value;
            }, true);
        return fail(52);
    } catch (const std::runtime_error&) {
        if (restart_store.vstart() != 2U) return fail(53);
        if (restart_store_data != std::array<u32, 4>{101U, 202U, 0U, 0U}) return fail(54);
    }
    inject_store_fault = false;
    restart_store.store32_strided(6, 0, 1,
        [](address_t) -> u32 { return 0U; },
        [&restart_store_data](address_t address, u32 value) {
            restart_store_data[static_cast<std::size_t>(address)] = value;
        }, true);
    if (restart_store.vstart() != 0U) return fail(55);
    if (restart_store_data != std::array<u32, 4>{101U, 202U, 303U, 404U}) return fail(56);

    // Vector divide/remainder follow scalar integer extreme-input rules.
    // Divide by zero returns all ones, remainder by zero returns the dividend.
    memory::Memory divide_memory(128);
    divide_memory.write32(0, 0x00400093U); // AVL=4
    divide_memory.write32(4, 0x00300113U); // x2=3 (vector scalar divisor)
    divide_memory.write32(8, vsetvli(0, 1, 0x10));
    divide_memory.write32(12, vector_rr(0x20, 1, 2, 1, 4, 2)); // vdivu.vv
    divide_memory.write32(16, vector_rr(0x21, 1, 2, 1, 5, 2)); // vdiv.vv
    divide_memory.write32(20, vector_rr(0x22, 1, 2, 1, 6, 2)); // vremu.vv
    divide_memory.write32(24, vector_rr(0x23, 1, 2, 1, 7, 2)); // vrem.vv
    divide_memory.write32(28, vector_vx(0x21, 1, 2, 2, 8, 6)); // vdiv.vx
    divide_memory.write32(32, 0x00100073U);
    cpu::CPU divide_cpu(divide_memory);
    divide_cpu.vector_unit().write(1, {3U, 3U, 0xFFFFFFFFU, 0U});
    divide_cpu.vector_unit().write(2, {20U, 0xFFFFFFECU, 0x80000000U, 7U});
    divide_cpu.run(40);
    if (divide_cpu.vector_unit().read(4) !=
        std::array<u32, 4>{6U, 0x5555554EU, 0U, 0xFFFFFFFFU}) return fail(70);
    if (divide_cpu.vector_unit().read(5) !=
        std::array<u32, 4>{6U, 0xFFFFFFFAU, 0x80000000U, 0xFFFFFFFFU}) return fail(71);
    if (divide_cpu.vector_unit().read(6) !=
        std::array<u32, 4>{2U, 2U, 0x80000000U, 7U}) return fail(72);
    if (divide_cpu.vector_unit().read(7) !=
        std::array<u32, 4>{2U, 0xFFFFFFFEU, 0U, 7U}) return fail(73);
    if (divide_cpu.vector_unit().read(8) !=
        std::array<u32, 4>{6U, 0xFFFFFFFAU, 0xD5555556U, 2U}) return fail(74);

    // Fractional LMUL must satisfy LMUL >= SEW/ELEN (ELEN=64).
    cpu::RVVUnit invalid_fractional;
    if (invalid_fractional.configure(8, 0x15) != 0U || !invalid_fractional.vill()) return fail(75);
    if (invalid_fractional.configure(2, 0x1F) != 0U || !invalid_fractional.vill()) return fail(76);

    // The comparison .vx and .vi forms produce packed mask bits.
    memory::Memory compare_memory(128);
    compare_memory.write32(0, 0x00400093U); // AVL=4
    compare_memory.write32(4, 0x00200113U); // x2=2
    compare_memory.write32(8, vsetvli(0, 1, 0x10));
    compare_memory.write32(12, vector_vx(0x1A, 1, 1, 2, 10)); // vmsltu.vx
    compare_memory.write32(16, vector_vi(0x1D, 1, 1, 2, 11)); // vmsle.vi
    compare_memory.write32(20, vector_vi(0x1F, 1, 1, 2, 12)); // vmsgt.vi
    compare_memory.write32(24, vector_vx(0x19, 1, 1, 2, 13)); // vmsne.vx
    compare_memory.write32(28, 0x00100073U);
    cpu::CPU compare_cpu(compare_memory);
    compare_cpu.vector_unit().write(1, {1U, 2U, 3U, 4U});
    compare_cpu.run(40);
    if (compare_cpu.vector_unit().read(10)[0] != 1U) return fail(77);
    if (compare_cpu.vector_unit().read(11)[0] != 3U) return fail(78);
    if (compare_cpu.vector_unit().read(12)[0] != 12U) return fail(79);
    if (compare_cpu.vector_unit().read(13)[0] != 13U) return fail(80);

    // Integer reductions use vs1[0] as the seed and respect v0 when masked.
    memory::Memory reduction_memory(128);
    reduction_memory.write32(0, 0x00400093U); // AVL=4
    reduction_memory.write32(4, vsetvli(0, 1, 0x10));
    reduction_memory.write32(8, vector_rr(0x00, 1, 2, 1, 4, 2)); // vredsum.vs
    reduction_memory.write32(12, vector_rr(0x04, 1, 2, 1, 5, 2)); // vredminu.vs
    reduction_memory.write32(16, vector_rr(0x06, 1, 2, 1, 6, 2)); // vredmaxu.vs
    reduction_memory.write32(20, vector_rr(0x02, 0, 2, 1, 7, 2)); // masked vredor.vs
    reduction_memory.write32(24, 0x00100073U);
    cpu::CPU reduction_cpu(reduction_memory);
    reduction_cpu.vector_unit().write(0, {0b0101U, 0U, 0U, 0U});
    reduction_cpu.vector_unit().write(1, {10U, 0U, 0U, 0U});
    reduction_cpu.vector_unit().write(2, {1U, 9U, 3U, 4U});
    reduction_cpu.run(40);
    if (reduction_cpu.vector_unit().read(4)[0] != 27U) return fail(81);
    if (reduction_cpu.vector_unit().read(5)[0] != 1U) return fail(82);
    if (reduction_cpu.vector_unit().read(6)[0] != 10U) return fail(83);
    if (reduction_cpu.vector_unit().read(7)[0] != 11U) return fail(84);

    // The eight mask logical instructions operate on packed mask bits.
    memory::Memory mask_logic_memory(128);
    mask_logic_memory.write32(0, 0x00400093U); // AVL=4
    mask_logic_memory.write32(4, vsetvli(0, 1, 0x10));
    mask_logic_memory.write32(8, vector_rr(0x18, 1, 1, 2, 4, 2)); // vmandnot.mm
    mask_logic_memory.write32(12, vector_rr(0x19, 1, 1, 2, 5, 2)); // vmand.mm
    mask_logic_memory.write32(16, vector_rr(0x1a, 1, 1, 2, 6, 2)); // vmor.mm
    mask_logic_memory.write32(20, vector_rr(0x1b, 1, 1, 2, 7, 2)); // vmxor.mm
    mask_logic_memory.write32(24, vector_rr(0x1c, 1, 1, 2, 8, 2)); // vmornot.mm
    mask_logic_memory.write32(28, vector_rr(0x1d, 1, 1, 2, 9, 2)); // vmnand.mm
    mask_logic_memory.write32(32, vector_rr(0x1e, 1, 1, 2, 10, 2)); // vmnor.mm
    mask_logic_memory.write32(36, vector_rr(0x1f, 1, 1, 2, 11, 2)); // vmxnor.mm
    mask_logic_memory.write32(40, 0x00100073U);
    cpu::CPU mask_logic_cpu(mask_logic_memory);
    mask_logic_cpu.vector_unit().write(1, {0b1100U, 0U, 0U, 0U});
    mask_logic_cpu.vector_unit().write(2, {0b1010U, 0U, 0U, 0U});
    mask_logic_cpu.run(50);
    if (mask_logic_cpu.vector_unit().read(4)[0] != 0b0100U) return fail(85);
    if (mask_logic_cpu.vector_unit().read(5)[0] != 0b1000U) return fail(86);
    if (mask_logic_cpu.vector_unit().read(6)[0] != 0b1110U) return fail(87);
    if (mask_logic_cpu.vector_unit().read(7)[0] != 0b0110U) return fail(88);
    if (mask_logic_cpu.vector_unit().read(8)[0] != 0b1101U) return fail(89);
    if (mask_logic_cpu.vector_unit().read(9)[0] != 0b0111U) return fail(90);
    if (mask_logic_cpu.vector_unit().read(10)[0] != 0b0001U) return fail(91);
    if (mask_logic_cpu.vector_unit().read(11)[0] != 0b1001U) return fail(92);

    // LMUL=m2 spans two architectural vector registers. Arithmetic, element
    // inspection, and unit-stride memory continue across the group boundary.
    memory::Memory group_memory(256);
    group_memory.write32(0, 0x00800093U); // AVL=8
    group_memory.write32(4, 0x04000113U); // x2=64 (source)
    group_memory.write32(8, 0x08000193U); // x3=128 (destination)
    group_memory.write32(12, vsetvli(0, 1, 0x11)); // e32,m2
    group_memory.write32(16, vector_rr(0x00, 1, 4, 2, 6)); // vadd.vv v6,v4,v2
    group_memory.write32(20, vector_load(6, 8, 2)); // vle32.v v8,(x2)
    group_memory.write32(24, vector_store(6, 8, 3)); // vse32.v v8,(x3)
    group_memory.write32(28, 0x00100073U);
    for (u32 i = 0; i < 8U; ++i) group_memory.write32(64U + i * 4U, 100U + i);
    cpu::CPU group_cpu(group_memory);
    group_cpu.vector_unit().write(2, {1U, 2U, 3U, 4U});
    group_cpu.vector_unit().write(3, {5U, 6U, 7U, 8U});
    group_cpu.vector_unit().write(4, {10U, 20U, 30U, 40U});
    group_cpu.vector_unit().write(5, {50U, 60U, 70U, 80U});
    group_cpu.vector_unit().write(0, {0xFFU, 0U, 0U, 0U});
    group_cpu.run(40);
    if (group_cpu.vector_unit().vl() != 8U || group_cpu.vector_unit().vlmax() != 8U) return fail(93);
    if (group_cpu.vector_unit().read(6) != std::array<u32, 4>{11U, 22U, 33U, 44U}) return fail(94);
    if (group_cpu.vector_unit().read(7) != std::array<u32, 4>{55U, 66U, 77U, 88U}) return fail(95);
    if (group_cpu.vector_unit().read_element(6, 4) != 55U ||
        group_cpu.vector_unit().read_element(8, 7) != 107U) return fail(96);
    for (u32 i = 0; i < 8U; ++i)
        if (group_memory.read32(128U + i * 4U) != 100U + i) return fail(97);

    // Reduction seed/result operands stay single registers even when vs2 is m2.
    memory::Memory group_reduction_memory(64);
    group_reduction_memory.write32(0, 0x00800093U); // AVL=8
    group_reduction_memory.write32(4, vsetvli(0, 1, 0x11)); // e32,m2
    group_reduction_memory.write32(8, vector_rr(0x00, 1, 4, 1, 3, 2)); // vredsum.vs v3,v4,v1
    group_reduction_memory.write32(12, 0x00100073U);
    cpu::CPU group_reduction_cpu(group_reduction_memory);
    group_reduction_cpu.vector_unit().write(1, {10U, 0U, 0U, 0U});
    group_reduction_cpu.vector_unit().write(4, {1U, 2U, 3U, 4U});
    group_reduction_cpu.vector_unit().write(5, {5U, 6U, 7U, 8U});
    group_reduction_cpu.run(20);
    if (group_reduction_cpu.vector_unit().read(3)[0] != 46U) return fail(103);

    // m4/m8 VLMAX scaling and the physical eight-register group boundary.
    cpu::RVVUnit wide_groups;
    if (wide_groups.configure(99, 0x12) != 16U) return fail(98); // e32,m4
    if (wide_groups.configure(99, 0x13) != 32U) return fail(99); // e32,m8
    if (wide_groups.configure(129, 0x03) != 128U) return fail(100); // e8,m8
    wide_groups.write_element(8, 127, 0xA5U);
    if (wide_groups.read_element(8, 127) != 0xA5U) return fail(101);
    bool rejected_misaligned_group = false;
    try {
        (void)wide_groups.configure(16, 0x11);
        wide_groups.execute(cpu::RVVUnit::Operation::Add, 7, 2, 4, true);
    } catch (const rvlabs::Error&) {
        rejected_misaligned_group = true;
    }
    if (!rejected_misaligned_group) return fail(102);

    // vcpop.m and vfirst.m write scalar integer results and respect vm/v0.
    memory::Memory mask_query_memory(128);
    mask_query_memory.write32(0, 0x00400093U); // AVL=4
    mask_query_memory.write32(4, vsetvli(0, 1, 0x10));
    mask_query_memory.write32(8, vector_vx(0x10, 0, 2, 16, 5, 6)); // vcpop.m x5,v2,v0
    mask_query_memory.write32(12, vector_vx(0x10, 1, 2, 17, 6, 6)); // vfirst.m x6,v2
    mask_query_memory.write32(16, vector_vx(0x10, 1, 3, 17, 7, 6)); // vfirst.m x7,v3
    mask_query_memory.write32(20, 0x00100073U);
    cpu::CPU mask_query_cpu(mask_query_memory);
    mask_query_cpu.vector_unit().write(0, {0b1101U, 0U, 0U, 0U}); // lanes 0,2,3 active
    mask_query_cpu.vector_unit().write(2, {0b1010U, 0U, 0U, 0U}); // source lanes 1,3 set
    mask_query_cpu.run(30);
    if (mask_query_cpu.registers().read(5) != 1U) return fail(104);
    if (mask_query_cpu.registers().read(6) != 1U) return fail(105);
    if (mask_query_cpu.registers().read(7) != std::numeric_limits<u64>::max()) return fail(106);

    // The prefix-mask instructions search only active source lanes.
    memory::Memory prefix_memory(128);
    prefix_memory.write32(0, 0x00400093U); // AVL=4
    prefix_memory.write32(4, vsetvli(0, 1, 0x10));
    prefix_memory.write32(8, vector_rr(0x14, 1, 2, 1, 4, 2)); // vmsbf.m
    prefix_memory.write32(12, vector_rr(0x14, 1, 2, 2, 5, 2)); // vmsof.m
    prefix_memory.write32(16, vector_rr(0x14, 1, 2, 3, 6, 2)); // vmsif.m
    prefix_memory.write32(20, vector_rr(0x14, 1, 2, 16, 7, 2)); // viota.m
    prefix_memory.write32(24, vector_rr(0x14, 1, 0, 17, 8, 2)); // vid.v
    prefix_memory.write32(28, 0x00100073U);
    cpu::CPU prefix_cpu(prefix_memory);
    prefix_cpu.vector_unit().write(2, {0b0100U, 0U, 0U, 0U});
    prefix_cpu.run(40);
    if ((prefix_cpu.vector_unit().read(4)[0] & 0xFU) != 0b0011U) return fail(108);
    if ((prefix_cpu.vector_unit().read(5)[0] & 0xFU) != 0b0100U) return fail(109);
    if ((prefix_cpu.vector_unit().read(6)[0] & 0xFU) != 0b0111U) return fail(110);
    if (prefix_cpu.vector_unit().read(7) != std::array<u32, 4>{0U, 0U, 0U, 1U}) return fail(111);
    if (prefix_cpu.vector_unit().read(8) != std::array<u32, 4>{0U, 1U, 2U, 3U}) return fail(112);

    // Masked viota counts only enabled source bits and preserves inactive lanes.
    memory::Memory masked_iota_memory(128);
    masked_iota_memory.write32(0, 0x00400093U); // AVL=4
    masked_iota_memory.write32(4, vsetvli(0, 1, 0x10));
    masked_iota_memory.write32(8, vector_rr(0x14, 0, 2, 16, 9, 2));
    masked_iota_memory.write32(12, 0x00100073U);
    cpu::CPU masked_iota_cpu(masked_iota_memory);
    masked_iota_cpu.vector_unit().write(0, {0b0111U, 0U, 0U, 0U});
    masked_iota_cpu.vector_unit().write(2, {0b1010U, 0U, 0U, 0U});
    masked_iota_cpu.vector_unit().write(9, {77U, 77U, 77U, 77U});
    masked_iota_cpu.run(20);
    if (masked_iota_cpu.vector_unit().read(9) != std::array<u32, 4>{0U, 0U, 1U, 77U}) return fail(113);

    // A set bit in a masked-off source lane is ignored by vmsbf.m.
    memory::Memory masked_prefix_memory(128);
    masked_prefix_memory.write32(0, 0x00400093U);
    masked_prefix_memory.write32(4, vsetvli(0, 1, 0x10));
    masked_prefix_memory.write32(8, vector_rr(0x14, 0, 2, 1, 8, 2));
    masked_prefix_memory.write32(12, 0x00100073U);
    cpu::CPU masked_prefix_cpu(masked_prefix_memory);
    masked_prefix_cpu.vector_unit().write(0, {0b1011U, 0U, 0U, 0U});
    masked_prefix_cpu.vector_unit().write(2, {0b0100U, 0U, 0U, 0U});
    masked_prefix_cpu.vector_unit().write(8, {0U, 0U, 0U, 0U});
    masked_prefix_cpu.run(20);
    if ((masked_prefix_cpu.vector_unit().read(8)[0] & 0xFU) != 0b1011U) return fail(114);

    // Gather and slide operations use lane indices, not scalar-width modulo.
    memory::Memory permutation_memory(192);
    permutation_memory.write32(0, 0x00400093U); // AVL=4
    permutation_memory.write32(4, 0x06300213U); // x4=99
    permutation_memory.write32(8, vsetvli(0, 1, 0x50)); // e32,m1,ta
    permutation_memory.write32(12, vector_rr(0x0C, 1, 2, 3, 4, 0)); // vrgather.vv
    permutation_memory.write32(16, vector_vx(0x0C, 1, 2, 4, 5, 4)); // vrgather.vx
    permutation_memory.write32(20, vector_vi(0x0C, 1, 2, 1, 6)); // vrgather.vi
    permutation_memory.write32(24, vector_vi(0x0E, 1, 2, 1, 7)); // vslideup.vi
    permutation_memory.write32(28, vector_vi(0x0F, 1, 2, 1, 8)); // vslidedown.vi
    permutation_memory.write32(32, vector_vx(0x0E, 1, 2, 4, 9, 6)); // vslide1up.vx
    permutation_memory.write32(36, vector_vx(0x0F, 1, 2, 4, 10, 6)); // vslide1down.vx
    permutation_memory.write32(40, vector_rr(0x17, 1, 2, 12, 11, 2)); // vcompress.vm
    permutation_memory.write32(44, 0x00100073U);
    cpu::CPU permutation_cpu(permutation_memory);
    permutation_cpu.vector_unit().write(2, {11U, 22U, 33U, 44U});
    permutation_cpu.vector_unit().write(3, {3U, 0U, 5U, 2U});
    permutation_cpu.vector_unit().write(12, {0b0101U, 0U, 0U, 0U}); // select lanes 0 and 2 for compress
    permutation_cpu.vector_unit().write(7, {100U, 100U, 100U, 100U});
    permutation_cpu.vector_unit().write(11, {0U, 0U, 0U, 0U});
    permutation_cpu.run(50);
    if (permutation_cpu.vector_unit().read(4) != std::array<u32, 4>{44U, 11U, 0U, 33U}) return fail(115);
    if (permutation_cpu.vector_unit().read(5) != std::array<u32, 4>{0U, 0U, 0U, 0U}) return fail(116);
    if (permutation_cpu.vector_unit().read(6) != std::array<u32, 4>{22U, 22U, 22U, 22U}) return fail(117);
    if (permutation_cpu.vector_unit().read(7) != std::array<u32, 4>{100U, 11U, 22U, 33U}) return fail(118);
    if (permutation_cpu.vector_unit().read(8) != std::array<u32, 4>{22U, 33U, 44U, 0U}) return fail(119);
    if (permutation_cpu.vector_unit().read(9) != std::array<u32, 4>{99U, 11U, 22U, 33U}) return fail(120);
    if (permutation_cpu.vector_unit().read(10) != std::array<u32, 4>{22U, 33U, 44U, 99U}) return fail(121);
    if (permutation_cpu.vector_unit().read(11) !=
        std::array<u32, 4>{11U, 33U, 0xFFFFFFFFU, 0xFFFFFFFFU}) return fail(122);

    cpu::RVVUnit mask_query_restart;
    (void)mask_query_restart.configure(4, 0x10);
    mask_query_restart.write_csr(cpu::RVVUnit::VSTART, 1);
    bool rejected_nonzero_vstart = false;
    try {
        (void)mask_query_restart.count_mask(2, false, true);
    } catch (const Error&) {
        rejected_nonzero_vstart = true;
    }
    if (!rejected_nonzero_vstart) return fail(107);

    std::cout << "RVV bounded integer subset tests passed.\n";
    return 0;
}
