#include "rvlabs/cpu/multicore.hpp"

#include <array>
#include <cstdint>
#include <iostream>

namespace {
int failures = 0;
#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: " #expr "\n"; \
    ++failures; \
} } while (false)

constexpr std::uint32_t encode_i(int imm, unsigned rs1, unsigned funct3, unsigned rd) {
    return (static_cast<std::uint32_t>(imm) & 0xFFFU) << 20U |
        (rs1 & 31U) << 15U | (funct3 & 7U) << 12U | (rd & 31U) << 7U | 0x13U;
}
constexpr std::uint32_t encode_b(int imm, unsigned rs2, unsigned rs1, unsigned funct3) {
    const auto value = static_cast<std::uint32_t>(imm) & 0x1FFFU;
    return ((value >> 12U) & 1U) << 31U |
        ((value >> 5U) & 0x3FU) << 25U | (rs2 & 31U) << 20U |
        (rs1 & 31U) << 15U | (funct3 & 7U) << 12U |
        ((value >> 1U) & 0xFU) << 8U | ((value >> 11U) & 1U) << 7U | 0x63U;
}
constexpr std::uint32_t encode_amo(unsigned funct5, unsigned rs2, unsigned rs1,
                                   unsigned funct3, unsigned rd) {
    return (funct5 & 31U) << 27U | (rs2 & 31U) << 20U |
        (rs1 & 31U) << 15U | (funct3 & 7U) << 12U |
        (rd & 31U) << 7U | 0x2FU;
}
}

int main() {
    using namespace rvlabs;

    memory::Memory memory(2048);
    memory.write64(512, 0);
    const std::array<u32, 6> program{
        encode_i(512, 0, 0, 1),             // address
        encode_amo(0b00010, 0, 1, 3, 2),    // LR.D x2,(x1)
        encode_i(1, 2, 0, 2),              // increment
        encode_amo(0b00011, 2, 1, 3, 3),    // SC.D x3,x2,(x1)
        encode_b(-12, 0, 3, 1),            // retry after failed SC
        0x00100073U                        // EBREAK
    };
    for (std::size_t index = 0; index < program.size(); ++index)
        memory.write32(static_cast<address_t>(index * 4U), program[index]);

    cpu::MulticorePipelineSystem system(memory, 2, 16, 64);
    system.set_entry_point(0, 0);
    system.set_entry_point(1, 0);
    system.run(1000);

    CHECK(system.halted());
    CHECK(system.core_count() == 2);
    CHECK(memory.read64(512) == 2);
    CHECK(system.statistics().cycles > 0);
    CHECK(system.statistics().instructions >= 12);
    CHECK(system.core(0).halted() && system.core(0).drained());
    CHECK(system.core(1).halted() && system.core(1).drained());
    CHECK(system.coherent_memory().statistics(0).atomic_operations >= 2);
    CHECK(system.coherent_memory().statistics(1).atomic_operations >= 2);

    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All multicore pipeline tests passed.\n";
    return 0;
}
