#include "rvlabs/common/config.hpp"
#include "rvlabs/common/errors.hpp"
#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/decoder.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/simulation/scheduler.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
int failures = 0;
#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: " #expr "\n"; \
    ++failures; \
} } while (false)

template<class F>
void check_throws(F&& function) {
    try { function(); CHECK(false); }
    catch (const rvlabs::MemoryError&) {}
}

constexpr std::uint32_t encode_i(int imm, unsigned rs1, unsigned funct3,
                                 unsigned rd, unsigned opcode = 0x13) {
    return (static_cast<std::uint32_t>(imm) & 0xFFFU) << 20U |
           (rs1 & 31U) << 15U | (funct3 & 7U) << 12U |
           (rd & 31U) << 7U | opcode;
}
constexpr std::uint32_t encode_s(int imm, unsigned rs2, unsigned rs1, unsigned funct3) {
    const auto value = static_cast<std::uint32_t>(imm) & 0xFFFU;
    return ((value >> 5U) & 0x7FU) << 25U | (rs2 & 31U) << 20U |
           (rs1 & 31U) << 15U | (funct3 & 7U) << 12U |
           (value & 31U) << 7U | 0x23U;
}
constexpr std::uint32_t encode_b(int imm, unsigned rs2, unsigned rs1, unsigned funct3) {
    const auto value = static_cast<std::uint32_t>(imm) & 0x1FFFU;
    return ((value >> 12U) & 1U) << 31U |
           ((value >> 5U) & 0x3FU) << 25U | (rs2 & 31U) << 20U |
           (rs1 & 31U) << 15U | (funct3 & 7U) << 12U |
           ((value >> 1U) & 0xFU) << 8U | ((value >> 11U) & 1U) << 7U | 0x63U;
}
constexpr std::uint32_t encode_r(unsigned funct7, unsigned rs2, unsigned rs1,
                                 unsigned funct3, unsigned rd, unsigned opcode = 0x33) {
    return (funct7 & 0x7FU) << 25U | (rs2 & 31U) << 20U |
           (rs1 & 31U) << 15U | (funct3 & 7U) << 12U |
           (rd & 31U) << 7U | opcode;
}
}

int main() {
    using namespace rvlabs;

    // Little-endian memory and unaligned accesses.
    memory::Memory mem(64);
    mem.write32(3, 0x12345678U);
    CHECK(mem.read8(3) == 0x78U);
    CHECK(mem.read16(4) == 0x3456U);
    CHECK(mem.read32(3) == 0x12345678U);
    mem.write64(8, 0xFEDCBA9876543210ULL);
    CHECK(mem.read64(8) == 0xFEDCBA9876543210ULL);
    mem.load(24, std::vector<u8>{1, 2, 3});
    CHECK(mem.read32(24) == 0x00030201U);
    check_throws([&] { (void)mem.read64(60); });
    check_throws([&] { mem.write8(64, 0); });

    // Architectural register zero is immutable.
    cpu::Registers regs;
    regs.write(0, 99);
    regs.write(1, 42);
    CHECK(regs.read(0) == 0);
    CHECK(regs.read(1) == 42);

    // Decoder covers representative RV64I encodings, including six-bit shifts.
    cpu::Decoder decoder;
    CHECK(decoder.decode(encode_i(7, 0, 0, 1)).opcode == cpu::Opcode::Addi);
    CHECK(decoder.decode(encode_i(40, 1, 1, 2)).opcode == cpu::Opcode::Slli);
    CHECK(decoder.decode(encode_i(0x407, 1, 5, 2)).opcode == cpu::Opcode::Srai);
    CHECK(decoder.decode(0x00000073U).opcode == cpu::Opcode::Ecall);
    CHECK(!decoder.decode(0xFFFFFFFFU).valid());

    // Execute a small program: x1=7, x2=35, x3=42, then EBREAK.
    memory::Memory program(64);
    const std::array<u32, 4> words{
        encode_i(7, 0, 0, 1),
        encode_i(35, 1, 0, 2),
        encode_r(0, 2, 1, 0, 3),
        0x00100073U
    };
    for (std::size_t i = 0; i < words.size(); ++i)
        program.write32(static_cast<address_t>(i * 4U), words[i]);
    cpu::CPU core(program);
    core.run();
    CHECK(core.halted());
    CHECK(core.registers().read(1) == 7);
    CHECK(core.registers().read(2) == 42);
    CHECK(core.registers().read(3) == 49);
    CHECK(core.pc() == 16);

    // Five-stage pipeline: forwarding, load-use interlock, branch flush and drain.
    memory::Memory piped_memory(256);
    const std::array<u32, 10> piped_program{
        encode_i(7, 0, 0, 1),
        encode_i(5, 1, 0, 2),
        encode_r(0, 2, 1, 0, 3),
        encode_s(128, 3, 0, 2),
        encode_i(128, 0, 2, 4, 0x03),
        encode_i(1, 4, 0, 5),
        encode_b(8, 5, 5, 0),
        encode_i(99, 0, 0, 6),
        encode_i(1, 5, 0, 7),
        0x00100073U
    };
    for (std::size_t i = 0; i < piped_program.size(); ++i)
        piped_memory.write32(static_cast<address_t>(i * 4U), piped_program[i]);
    cpu::PipelineCPU pipeline(piped_memory);
    pipeline.run(100);
    CHECK(pipeline.halted());
    CHECK(pipeline.drained());
    CHECK(pipeline.read_register(3) == 19);
    CHECK(pipeline.read_register(4) == 19);
    CHECK(pipeline.read_register(5) == 20);
    CHECK(pipeline.read_register(6) == 0);
    CHECK(pipeline.read_register(7) == 21);
    CHECK(pipeline.statistics().data_stalls >= 1);
    CHECK(pipeline.statistics().control_flushes >= 1);
    CHECK(pipeline.statistics().retired == 9);

    // Deterministic scheduler callback order and reset behavior.
    simulation::Scheduler scheduler;
    std::vector<cycle_t> seen;
    scheduler.add_tick_callback([&](cycle_t cycle) { seen.push_back(cycle); });
    scheduler.run(3);
    CHECK((seen == std::vector<cycle_t>{1, 2, 3}));
    CHECK(scheduler.statistics().cycles == 3);
    scheduler.reset();
    CHECK(scheduler.clock().cycles() == 0);

    gpu::GPU gpu(2);
    CHECK(gpu.warp(0).active_mask().all());
    CHECK(gpu.warp(0).lane(31).id == 31);
    gpu.warp(0).set_active(3, false);
    CHECK(!gpu.warp(0).active_mask().test(3));
    CHECK(!gpu.warp(0).complete());
    gpu.tick();
    CHECK(gpu.warp_count() == 2 && gpu.cycles() == 1);
    CHECK(config::DEFAULT_GPU.datapath_width == 128);

    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All RISC-V Labs smoke tests passed.\n";
    return 0;
}
