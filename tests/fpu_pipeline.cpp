#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/csr.hpp"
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
    if (interpreter.csrs().read(CSRFile::FFLAGS) != 1U) return 5;
    cpu::PipelineCPU flags_pipeline(flags_memory);
    flags_pipeline.run(100);
    if (flags_pipeline.csrs().read(CSRFile::FFLAGS) != 1U) return 6;
    // FCLASS reads an FP source but retires to an integer destination.
    memory::Memory class_memory(128);
    class_memory.write32(0, encode_fp(0x70, 0, 5, 1, 6)); // FCLASS.S x6, f5
    class_memory.write32(4, encode_fp(0x71, 0, 7, 1, 8)); // FCLASS.D x8, f7
    class_memory.write32(8, 0x00100073U);
    cpu::PipelineCPU class_pipeline(class_memory);
    class_pipeline.write_fp_register(5, FPU::box_single(0xFF800000U));
    class_pipeline.write_fp_register(7, 0x7FF8000000000000ULL);
    class_pipeline.run(100);
    if (class_pipeline.read_register(6) != (1U << 0U)) return 7;
    if (class_pipeline.read_register(8) != (1U << 9U)) return 8;

    // FCVT.W.S uses RNE, writes an integer register, and accrues NX.
    memory::Memory conversion_memory(128);
    conversion_memory.write32(0, encode_fp(0x60, 0, 5, 0, 6)); // FCVT.W.S x6, f5
    conversion_memory.write32(4, encode_fp(0x68, 0, 6, 0, 7)); // FCVT.S.W f7, x6
    conversion_memory.write32(8, 0x00100073U);
    cpu::PipelineCPU conversion_pipeline(conversion_memory);
    conversion_pipeline.write_fp_register(5, FPU::box_single(0x3FC00000U)); // 1.5
    conversion_pipeline.run(100);
    if (conversion_pipeline.read_register(6) != 2U) return 9;
    if (FPU::unbox_single(conversion_pipeline.read_fp_register(7)) != 0x40000000U) return 10;
    if ((conversion_pipeline.csrs().read(CSRFile::FFLAGS) & 1U) == 0) return 11;

    memory::Memory conversion_interpreter_memory(128);
    conversion_interpreter_memory.write32(0, encode_fp(0x60, 0, 5, 0, 6));
    conversion_interpreter_memory.write32(4, encode_fp(0x68, 0, 6, 0, 7));
    conversion_interpreter_memory.write32(8, 0x00100073U);
    cpu::CPU conversion_interpreter(conversion_interpreter_memory);
    conversion_interpreter.write_fp_register(5, FPU::box_single(0x3FC00000U));
    conversion_interpreter.run(20);
    if (conversion_interpreter.registers().read(6) != 2U) return 12;
    if (FPU::unbox_single(conversion_interpreter.read_fp_register(7)) != 0x40000000U) return 13;

    // Dynamic rm=111 reads FRM. With FRM=RUP, 1.0 + half an ulp
    // rounds to the next representable single in both engines.
    memory::Memory dynamic_rounding_memory(256);
    dynamic_rounding_memory.write32(128, 0x3F800000U);
    dynamic_rounding_memory.write32(132, 0x33800000U);
    const std::array<u32, 5> dynamic_rounding_program{
        encode_i(128, 0, 0, 1),
        encode_fp_load(0, 1, 2, 1),
        encode_fp_load(4, 1, 2, 2),
        encode_fp(0x00, 2, 1, 7, 3), // FADD.S f3,f1,f2,dyn
        0x00100073U
    };
    for (std::size_t i = 0; i < dynamic_rounding_program.size(); ++i)
        dynamic_rounding_memory.write32(static_cast<address_t>(i * 4U), dynamic_rounding_program[i]);
    cpu::CPU dynamic_interpreter(dynamic_rounding_memory);
    dynamic_interpreter.csrs().write(CSRFile::FRM, 3U);
    dynamic_interpreter.run(100);
    if (FPU::unbox_single(dynamic_interpreter.read_fp_register(3)) != 0x3F800001U) return 14;
    cpu::PipelineCPU dynamic_pipeline(dynamic_rounding_memory);
    dynamic_pipeline.csrs().write(CSRFile::FRM, 3U);
    dynamic_pipeline.run(100);
    if (FPU::unbox_single(dynamic_pipeline.read_fp_register(3)) != 0x3F800001U) return 15;


    // FSQRT.S and FMADD.S travel through the actual pipeline and retire FP flags/results.
    memory::Memory fused_pipeline_memory(128);
    fused_pipeline_memory.write32(0, encode_fp(0x2C, 0, 5, 0, 6)); // FSQRT.S f6,f5
    const u32 fmadd = (3U << 27U) | (2U << 20U) | (1U << 15U) | (0U << 12U) | (7U << 7U) | 0x43U;
    fused_pipeline_memory.write32(4, fmadd); // FMADD.S f7,f1,f2,f3
    fused_pipeline_memory.write32(8, 0x00100073U);
    cpu::PipelineCPU fused_pipeline(fused_pipeline_memory);
    fused_pipeline.write_fp_register(5, FPU::box_single(0x40800000U)); // 4
    fused_pipeline.write_fp_register(1, FPU::box_single(0x3FC00000U)); // 1.5
    fused_pipeline.write_fp_register(2, FPU::box_single(0x40000000U)); // 2
    fused_pipeline.write_fp_register(3, FPU::box_single(0x40400000U)); // 3
    fused_pipeline.run(100);
    if (FPU::unbox_single(fused_pipeline.read_fp_register(6)) != 0x40000000U) return 16;
    if (FPU::unbox_single(fused_pipeline.read_fp_register(7)) != 0x40C00000U) return 17;
    std::cout << "RV64F/D pipeline subset tests passed.\n";
    return 0;
}
