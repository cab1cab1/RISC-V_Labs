#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/csr.hpp"
#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>

namespace {
[[nodiscard]] constexpr rvlabs::u32 encode_i(int immediate, int rs1, int funct3, int rd) {
    return (static_cast<rvlabs::u32>(immediate) & 0xFFFU) << 20U |
        static_cast<rvlabs::u32>(rs1) << 15U |
        static_cast<rvlabs::u32>(funct3) << 12U |
        static_cast<rvlabs::u32>(rd) << 7U | 0x13U;
}
[[nodiscard]] constexpr rvlabs::u32 encode_fp(rvlabs::u8 funct7, rvlabs::u8 rs2,
                                               rvlabs::u8 rs1, rvlabs::u8 funct3,
                                               rvlabs::u8 rd) {
    return static_cast<rvlabs::u32>(funct7) << 25U |
        static_cast<rvlabs::u32>(rs2) << 20U |
        static_cast<rvlabs::u32>(rs1) << 15U |
        static_cast<rvlabs::u32>(funct3) << 12U |
        static_cast<rvlabs::u32>(rd) << 7U | 0x53U;
}
[[nodiscard]] constexpr rvlabs::u32 encode_u(int immediate, int rd) {
    return (static_cast<rvlabs::u32>(immediate) & 0xFFFFFU) << 12U |
        static_cast<rvlabs::u32>(rd) << 7U | 0x37U;
}
[[nodiscard]] constexpr rvlabs::u32 encode_fp_load(int immediate, int rs1, int funct3, int rd) {
    return (static_cast<rvlabs::u32>(immediate) & 0xFFFU) << 20U |
        static_cast<rvlabs::u32>(rs1) << 15U |
        static_cast<rvlabs::u32>(funct3) << 12U |
        static_cast<rvlabs::u32>(rd) << 7U | 0x07U;
}
[[nodiscard]] constexpr rvlabs::u32 encode_fp_store(int immediate, int rs2, int rs1, int funct3) {
    const auto value = static_cast<rvlabs::u32>(immediate);
    return ((value >> 5U) & 0x7FU) << 25U |
        static_cast<rvlabs::u32>(rs2) << 20U |
        static_cast<rvlabs::u32>(rs1) << 15U |
        static_cast<rvlabs::u32>(funct3) << 12U |
        (value & 0x1FU) << 7U | 0x27U;
}
}

int main() {
    using namespace rvlabs;
    using namespace rvlabs::cpu;
    memory::Memory memory(1024);
    memory.write32(256, std::bit_cast<u32>(1.5F));
    memory.write32(260, std::bit_cast<u32>(2.25F));

    const std::array<u32, 6> program{
        encode_i(256, 0, 0, 1),                    // ADDI x1, x0, 256
        encode_fp_load(0, 1, 2, 1),                // FLW f1, 0(x1)
        encode_fp_load(4, 1, 2, 2),                // FLW f2, 4(x1)
        encode_fp(0x00, 2, 1, 0, 3),               // FADD.S f3, f1, f2
        encode_fp_store(8, 3, 1, 2),               // FSW f3, 8(x1)
        encode_fp(0x50, 3, 3, 2, 4)                // FEQ.S x4, f3, f3
    };
    for (std::size_t i = 0; i < program.size(); ++i)
        memory.write32(static_cast<address_t>(i * 4U), program[i]);
    memory.write32(program.size() * 4U, 0x00100073U); // EBREAK

    cpu::PipelineCPU pipeline(memory);
    pipeline.run(100);
    if (!pipeline.halted() || !pipeline.drained()) return 1;
    if (pipeline.read_register(4) != 1) return 2;
    if (std::bit_cast<float>(cpu::FPU::unbox_single(pipeline.read_fp_register(3))) != 3.75F) return 3;
    if (memory.read32(264) != std::bit_cast<u32>(3.75F)) return 4;
    // RNE tie addition accrues NX in FFLAGS in both execution engines.
    memory::Memory flags_memory(256);
    flags_memory.write32(128, 0x3F800000U); // 1.0f
    flags_memory.write32(132, 0x33800000U); // half an ulp at 1.0f
    const std::array<u32, 5> flags_program{
        encode_i(128, 0, 0, 1),
        encode_fp_load(0, 1, 2, 1),
        encode_fp_load(4, 1, 2, 2),
        encode_fp(0x00, 2, 1, 0, 3),
        0x00100073U
    };
    for (std::size_t i = 0; i < flags_program.size(); ++i)
        flags_memory.write32(static_cast<address_t>(i * 4U), flags_program[i]);
    cpu::CPU interpreter(flags_memory);
    interpreter.run(100);
    if (interpreter.csrs().read(CSRFile::FFLAGS) != 1U) { std::cerr << "interpreter FFLAGS mismatch: " << interpreter.csrs().read(CSRFile::FFLAGS) << '\\n'; return 5; }
    cpu::PipelineCPU flags_pipeline(flags_memory);
    flags_pipeline.run(100);
    if (flags_pipeline.csrs().read(CSRFile::FFLAGS) != 1U) { std::cerr << "pipeline FFLAGS mismatch: " << flags_pipeline.csrs().read(CSRFile::FFLAGS) << '\\n'; return 6; }
    // FCLASS and FMV.X/W/D are bit-preserving architectural operations.
    memory::Memory move_memory(512);
    move_memory.write32(256, 0x7FC00000U); // quiet NaN
    move_memory.write64(264, 0x3FF8000000000000ULL); // 1.5 double
    move_memory.write64(272, 0x4002000000000000ULL); // 2.25 double
    const std::array<u32, 12> move_program{
        encode_i(256, 0, 0, 1),
        encode_fp_load(0, 1, 2, 1),
        encode_fp(0x70, 0, 1, 1, 5), // FCLASS.S x5,f1
        encode_fp(0x70, 0, 1, 0, 6), // FMV.X.W x6,f1
        encode_fp_load(8, 1, 3, 4),
        encode_fp(0x71, 0, 4, 1, 7), // FCLASS.D x7,f4
        encode_fp(0x71, 0, 4, 0, 8), // FMV.X.D x8,f4
        (16U << 20U) | (1U << 15U) | (3U << 12U) | (3U << 7U) | 0x03U, // LD x3,16(x1)
        encode_fp(0x79, 0, 3, 0, 3), // FMV.D.X f3,x3
        encode_u(0x3F800, 2), // LUI x2,0x3f800
        encode_fp(0x78, 0, 2, 0, 2), // FMV.W.X f2,x2
        0x00100073U
    };
    for (std::size_t i = 0; i < move_program.size(); ++i)
        move_memory.write32(static_cast<address_t>(i * 4U), move_program[i]);
    cpu::CPU move_interpreter(move_memory);
    move_interpreter.run(200);
    if (move_interpreter.registers().read(5) != (1U << 9U)) { std::cerr << "interpreter FCLASS.S mismatch: " << move_interpreter.registers().read(5) << '\\n'; return 7; }
    if (move_interpreter.registers().read(6) != 0x7FC00000U) { std::cerr << "interpreter FMV.X.W mismatch\\n"; return 8; }
    if (move_interpreter.registers().read(7) != (1U << 6U)) { std::cerr << "interpreter FCLASS.D mismatch\\n"; return 9; }
    if (move_interpreter.registers().read(8) != 0x3FF8000000000000ULL) { std::cerr << "interpreter FMV.X.D mismatch\\n"; return 10; }
    if (move_interpreter.read_fp_register(3) != 0x4002000000000000ULL) { std::cerr << "interpreter FMV.D.X mismatch\\n"; return 11; }
    if (move_interpreter.read_fp_register(2) != FPU::box_single(0x3F800000U)) { std::cerr << "interpreter FMV.W.X mismatch\\n"; return 12; }
    cpu::PipelineCPU move_pipeline(move_memory);
    move_pipeline.run(200);
    if (move_pipeline.read_register(5) != (1U << 9U)) { std::cerr << "pipeline FCLASS.S mismatch: " << move_pipeline.read_register(5) << '\\n'; return 13; }
    if (move_pipeline.read_register(6) != 0x7FC00000U) { std::cerr << "pipeline FMV.X.W mismatch\\n"; return 14; }
    if (move_pipeline.read_register(7) != (1U << 6U)) { std::cerr << "pipeline FCLASS.D mismatch\\n"; return 15; }
    if (move_pipeline.read_register(8) != 0x3FF8000000000000ULL) { std::cerr << "pipeline FMV.X.D mismatch\\n"; return 16; }
    if (move_pipeline.read_fp_register(3) != 0x4002000000000000ULL) { std::cerr << "pipeline FMV.D.X mismatch\\n"; return 17; }
    if (move_pipeline.read_fp_register(2) != FPU::box_single(0x3F800000U)) { std::cerr << "pipeline FMV.W.X mismatch\\n"; return 18; }
    // Integer and S/D format conversions use RNE and accrue NX precisely.
    memory::Memory conversion_memory(512);
    conversion_memory.write32(256, 0x3FE00000U); // 1.75f
    conversion_memory.write64(264, 0x3FFC000000000000ULL); // 1.75
    const std::array<u32, 9> conversion_program{
        encode_i(256, 0, 0, 1),
        encode_fp_load(0, 1, 2, 1),
        encode_fp(0x60, 0, 1, 0, 5), // FCVT.W.S x5,f1
        encode_fp(0x60, 1, 1, 0, 6), // FCVT.WU.S x6,f1
        encode_fp(0x68, 0, 5, 0, 2), // FCVT.S.W f2,x5
        encode_fp_load(8, 1, 3, 3),
        encode_fp(0x20, 1, 3, 0, 4), // FCVT.S.D f4,f3
        encode_fp(0x21, 0, 4, 0, 5), // FCVT.D.S f5,f4
        0x00100073U
    };
    for (std::size_t i = 0; i < conversion_program.size(); ++i)
        conversion_memory.write32(static_cast<address_t>(i * 4U), conversion_program[i]);
    cpu::CPU conversion_interpreter(conversion_memory);
    conversion_interpreter.run(200);
    if (conversion_interpreter.registers().read(5) != 2U || conversion_interpreter.registers().read(6) != 2U) return 19;
    if (conversion_interpreter.read_fp_register(2) != cpu::FPU::box_single(0x40000000U)) return 20;
    if (conversion_interpreter.read_fp_register(4) != cpu::FPU::box_single(0x3FE00000U)) return 21;
    if (conversion_interpreter.read_fp_register(5) != 0x3FFC000000000000ULL) return 22;
    if ((conversion_interpreter.csrs().read(cpu::CSRFile::FFLAGS) & 1U) == 0) return 23;
    cpu::PipelineCPU conversion_pipeline(conversion_memory);
    conversion_pipeline.run(200);
    if (conversion_pipeline.read_register(5) != 2U || conversion_pipeline.read_register(6) != 2U) return 24;
    if (conversion_pipeline.read_fp_register(2) != cpu::FPU::box_single(0x40000000U)) return 25;
    if (conversion_pipeline.read_fp_register(4) != cpu::FPU::box_single(0x3FE00000U)) return 26;
    if (conversion_pipeline.read_fp_register(5) != 0x3FFC000000000000ULL) return 27;
    if ((conversion_pipeline.csrs().read(cpu::CSRFile::FFLAGS) & 1U) == 0) return 28;
    std::cout << "RV64F/D pipeline subset tests passed.\n";
    return 0;
}
