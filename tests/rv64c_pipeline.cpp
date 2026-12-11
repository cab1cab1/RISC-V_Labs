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
    std::cout << "RV64C variable-length pipeline fetch tests passed.\n";
    return 0;
}
