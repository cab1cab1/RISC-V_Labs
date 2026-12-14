#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/memory/memory.hpp"

#include <cstdint>
#include <iostream>

int main() {
    using namespace rvlabs;
    memory::Memory memory(256);
    // C.LI x1, 5; C.ADDI x1, 1; C.EBREAK.
    memory.write16(0, 0x4095U);
    memory.write16(2, 0x0085U);
    memory.write16(4, 0x9002U);

    cpu::PipelineCPU pipeline(memory);
    pipeline.run(100);
    if (!pipeline.halted() || !pipeline.drained()) return 1;
    if (pipeline.read_register(1) != 6U) return 2;
    if (pipeline.statistics().retired != 3U) return 3;
    // A compressed direct jump may target PC=2 (IALIGN=16).
    memory::Memory branch_memory(256);
    branch_memory.write16(0, 0xA009U); // C.J +2
    branch_memory.write16(2, 0x409DU); // C.LI x1, 7
    branch_memory.write16(4, 0x9002U); // C.EBREAK
    cpu::PipelineCPU branch_pipeline(branch_memory);
    branch_pipeline.run(100);
    if (!branch_pipeline.halted() || branch_pipeline.read_register(1) != 7U) return 4;

    // A 32-bit instruction may begin at PC=2 when IALIGN=16.
    memory::Memory mixed_memory(256);
    mixed_memory.write16(0, 0xA009U); // C.J +2
    mixed_memory.write32(2, 0x00700093U); // ADDI x1, x0, 7 (at PC=2)
    mixed_memory.write16(6, 0x9002U); // C.EBREAK
    cpu::PipelineCPU mixed_pipeline(mixed_memory);
    mixed_pipeline.run(100);
    if (!mixed_pipeline.halted() || mixed_pipeline.read_register(1) != 7U) return 8;

    // C.JALR writes PC+2 to x1 and discards the sequential instruction.
    memory::Memory link_memory(256);
    link_memory.write16(0, 0x4119U); // C.LI x2, 6
    link_memory.write16(2, 0x9102U); // C.JALR x2
    link_memory.write16(4, 0x40E5U); // C.LI x1, 25 (wrong path)
    link_memory.write16(6, 0x9002U); // C.EBREAK
    cpu::PipelineCPU link_pipeline(link_memory);
    link_pipeline.run(100);
    if (!link_pipeline.halted() || link_pipeline.read_register(1) != 4U) return 5;

    // The functional interpreter shares decompression and variable PC advance.
    memory::Memory interpreter_memory(256);
    interpreter_memory.write16(0, 0x4095U);
    interpreter_memory.write16(2, 0x0085U);
    interpreter_memory.write16(4, 0x9002U);
    cpu::CPU interpreter(interpreter_memory);
    interpreter.run(10);
    if (!interpreter.halted() || interpreter.registers().read(1) != 6U) return 6;

    memory::Memory interpreter_link_memory(256);
    interpreter_link_memory.write16(0, 0x4119U);
    interpreter_link_memory.write16(2, 0x9102U);
    interpreter_link_memory.write16(4, 0x40E5U);
    interpreter_link_memory.write16(6, 0x9002U);
    cpu::CPU interpreter_link(interpreter_link_memory);
    interpreter_link.run(10);
    if (!interpreter_link.halted() || interpreter_link.registers().read(1) != 4U) return 7;

    // RV64C floating-point memory forms participate in the same mixed-width
    // fetch path and preserve the full 64-bit payload through FLD/FSD.
    memory::Memory compressed_fp_memory(256);
    compressed_fp_memory.write64(64, 0x3FF4000000000000ULL); // 1.25
    compressed_fp_memory.write32(0, 0x04000413U); // ADDI x8,x0,64
    compressed_fp_memory.write16(4, 0x2000U);    // C.FLD f8,0(x8)
    compressed_fp_memory.write16(6, 0xA400U);    // C.FSD f8,8(x8)
    compressed_fp_memory.write16(8, 0x9002U);    // C.EBREAK
    cpu::PipelineCPU compressed_fp_pipeline(compressed_fp_memory);
    compressed_fp_pipeline.run(100);
    if (!compressed_fp_pipeline.halted() || !compressed_fp_pipeline.drained()) { std::cerr << "compressed FP pipeline halt/drain failed\n"; return 9; }
    if (compressed_fp_pipeline.read_fp_register(8) != 0x3FF4000000000000ULL) { std::cerr << "compressed FP pipeline FLD value: " << std::hex << compressed_fp_pipeline.read_fp_register(8) << "\n"; return 10; }
    if (compressed_fp_memory.read64(72) != 0x3FF4000000000000ULL) { std::cerr << "compressed FP pipeline FSD value: " << std::hex << compressed_fp_memory.read64(72) << "\n"; return 11; }

    memory::Memory compressed_fp_interpreter_memory(256);
    compressed_fp_interpreter_memory.write64(64, 0xC004000000000000ULL); // -2.5
    compressed_fp_interpreter_memory.write32(0, 0x04000413U);
    compressed_fp_interpreter_memory.write16(4, 0x2000U);
    compressed_fp_interpreter_memory.write16(6, 0xA400U);
    compressed_fp_interpreter_memory.write16(8, 0x9002U);
    cpu::CPU compressed_fp_interpreter(compressed_fp_interpreter_memory);
    compressed_fp_interpreter.run(20);
    if (!compressed_fp_interpreter.halted()) { std::cerr << "compressed FP interpreter halt failed\n"; return 12; }
    if (compressed_fp_interpreter.read_fp_register(8) != 0xC004000000000000ULL) { std::cerr << "compressed FP interpreter FLD value: " << std::hex << compressed_fp_interpreter.read_fp_register(8) << "\n"; return 13; }
    if (compressed_fp_interpreter_memory.read64(72) != 0xC004000000000000ULL) { std::cerr << "compressed FP interpreter FSD value: " << std::hex << compressed_fp_interpreter_memory.read64(72) << "\n"; return 14; }

    std::cout << "RV64C variable-length CPU fetch tests passed.\n";
    return 0;
}
