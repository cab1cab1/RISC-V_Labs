#include "rvlabs/common/config.hpp"
#include "rvlabs/common/errors.hpp"
#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/multicore.hpp"
#include "rvlabs/cpu/alu.hpp"
#include "rvlabs/cpu/decoder.hpp"
#include "rvlabs/cpu/branch_predictor.hpp"
#include "rvlabs/cpu/csr.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/gpu/instruction.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/memory/cache.hpp"
#include "rvlabs/simulation/scheduler.hpp"

#include <array>
#include <bit>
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
void check_error(F&& function) {
    try { function(); CHECK(false); }
    catch (const rvlabs::Error&) {}
}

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
constexpr std::uint32_t encode_u(int imm, unsigned rd, unsigned opcode) {
    return (static_cast<std::uint32_t>(imm) & 0xFFFFF000U) |
           (rd & 31U) << 7U | (opcode & 0x7FU);
}
constexpr std::uint32_t encode_j(int imm, unsigned rd) {
    const auto value = static_cast<std::uint32_t>(imm) & 0x1FFFFFU;
    return ((value >> 20U) & 1U) << 31U |
           ((value >> 1U) & 0x3FFU) << 21U |
           ((value >> 11U) & 1U) << 20U |
           ((value >> 12U) & 0xFFU) << 12U |
           (rd & 31U) << 7U | 0x6FU;
}
constexpr std::uint32_t encode_csr(unsigned csr, unsigned rs1, unsigned funct3, unsigned rd) {
    return (csr & 0xFFFU) << 20U | (rs1 & 31U) << 15U |
           (funct3 & 7U) << 12U | (rd & 31U) << 7U | 0x73U;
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

    // Deterministic write-through, no-write-allocate cache behavior.
    memory::Memory cache_backing(128);
    cache_backing.write32(0, 0x11223344U);
    memory::CacheConfig cache_config;
    cache_config.capacity_bytes = 32;
    cache_config.line_size = 16;
    cache_config.associativity = 1;
    cache_config.hit_latency = 1;
    cache_config.miss_latency = 10;
    memory::Cache cache(cache_backing, cache_config,
        memory::CachePolicy::DirectMapped, memory::ReplacementPolicy::LRU);
    const auto first_read = cache.read32(0);
    CHECK(first_read.value == 0x11223344U && first_read.latency == 10);
    const auto second_read = cache.read32(0);
    CHECK(second_read.value == 0x11223344U && second_read.latency == 1);
    CHECK(cache.write32(4, 0xAABBCCDDU) == 1);
    CHECK(cache_backing.read32(4) == 0xAABBCCDDU);
    CHECK(cache.read32(4).value == 0xAABBCCDDU);
    (void)cache.read32(32); // Same set as line zero: evicts it.
    CHECK(cache.statistics().evictions == 1);
    CHECK(cache.read32(0).latency == 10);
    CHECK(cache.statistics().hits >= 2);
    CHECK(cache.statistics().misses >= 3);
    cache.reset();
    CHECK(cache.statistics().reads == 0 && cache.statistics().misses == 0);
    check_error([&] {
        memory::Cache invalid(cache_backing,
            memory::CacheConfig{30, 16, 1, 1, 10});
        (void)invalid;
    });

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
    CHECK(decoder.decode(encode_csr(cpu::CSRFile::MEPC, 0, 2, 5)).opcode == cpu::Opcode::Csrrs);
    CHECK(decoder.decode(0x30200073U).opcode == cpu::Opcode::Mret);
    CHECK(decoder.decode(encode_r(1, 2, 1, 0, 3)).opcode == cpu::Opcode::Mul);
    CHECK(decoder.decode(encode_r(1, 2, 1, 4, 3)).opcode == cpu::Opcode::Div);
    CHECK(decoder.decode(encode_r(1, 2, 1, 7, 3)).opcode == cpu::Opcode::Remu);
    CHECK(decoder.decode(encode_r(1, 2, 1, 0, 3, 0x3B)).opcode == cpu::Opcode::Mulw);
    CHECK(!decoder.decode(0xFFFFFFFFU).valid());

    // Bimodal predictor learns taken branches and their targets.
    cpu::BranchPredictor predictor({cpu::PredictorKind::Bimodal, 16});
    auto prediction = predictor.predict(0x100);
    CHECK(!prediction.taken);
    predictor.update(0x100, true, 0x180, false);
    prediction = predictor.predict(0x100);
    CHECK(prediction.taken && prediction.target_valid && prediction.target == 0x180);
    predictor.update(0x100, true, 0x180, true);
    prediction = predictor.predict(0x100);
    CHECK(prediction.taken);
    predictor.update(0x100, true, 0x180, true);
    CHECK(predictor.statistics().predictions == 3);
    CHECK(predictor.statistics().correct == 2);
    CHECK(predictor.statistics().incorrect == 1);
    predictor.reset();
    CHECK(predictor.statistics().predictions == 0);
    check_error([&] { cpu::BranchPredictor invalid({cpu::PredictorKind::Bimodal, 12}); });

    // Machine CSR state, trap entry/return, and vectored interrupt addresses.
    cpu::CSRFile csrs;
    CHECK((csrs.read(cpu::CSRFile::MISA) & (u64{1} << 12U)) != 0); // M extension advertised.
    CHECK((csrs.read(cpu::CSRFile::MISA) & (u64{1} << 2U)) != 0); // C extension advertised.
    csrs.write(cpu::CSRFile::MTVEC, 0x100);
    csrs.write(cpu::CSRFile::MSTATUS, u64{1} << 3U);
    const address_t trap_handler = csrs.enter_trap(
        cpu::TrapCause::IllegalInstruction, 0x24, 0xFFFFFFFFU);
    CHECK(trap_handler == 0x100);
    CHECK(csrs.read(cpu::CSRFile::MEPC) == 0x24);
    CHECK(csrs.read(cpu::CSRFile::MCAUSE) == 2);
    CHECK(csrs.read(cpu::CSRFile::MTVAL) == 0xFFFFFFFFU);
    CHECK((csrs.read(cpu::CSRFile::MSTATUS) & (u64{1} << 3U)) == 0);
    CHECK((csrs.read(cpu::CSRFile::MSTATUS) & (u64{1} << 7U)) != 0);
    CHECK(csrs.return_from_trap() == 0x24);
    CHECK((csrs.read(cpu::CSRFile::MSTATUS) & (u64{1} << 3U)) != 0);
    csrs.write(cpu::CSRFile::MEPC, 0x27);
    CHECK(csrs.read(cpu::CSRFile::MEPC) == 0x26);
    csrs.write(cpu::CSRFile::MTVEC, 0x201);
    CHECK(csrs.enter_interrupt(7, 0x40) == 0x21C);
    CHECK((csrs.read(cpu::CSRFile::MCAUSE) >> 63U) == 1);
    csrs.set_counters(123, 45);
    CHECK(csrs.read(cpu::CSRFile::CYCLE) == 123);
    CHECK(csrs.read(cpu::CSRFile::INSTRET) == 45);
    check_error([&] { csrs.write(cpu::CSRFile::MISA, 0); });
    check_error([&] { csrs.write(cpu::CSRFile::MTVEC, 0x102); });
    csrs.write(cpu::CSRFile::MSTATUS, u64{1} << 12U); // Reserved MPP coerces to U.
    CHECK((csrs.read(cpu::CSRFile::MSTATUS) & (u64{3} << 11U)) == 0);
    csrs.write(cpu::CSRFile::MSTATUS, u64{3} << 11U);
    CHECK((csrs.read(cpu::CSRFile::MSTATUS) & (u64{3} << 11U)) == (u64{3} << 11U));

    csrs.set_privilege(cpu::PrivilegeLevel::User);
    check_error([&] { (void)csrs.read(cpu::CSRFile::MSTATUS); });
    check_error([&] { csrs.write(cpu::CSRFile::MSCRATCH, 1); });
    const address_t user_trap = csrs.enter_trap(
        cpu::TrapCause::EnvironmentCallFromUser, 0x80, 0);
    CHECK(user_trap == 0x200);
    CHECK(csrs.privilege() == cpu::PrivilegeLevel::Machine);
    CHECK(csrs.return_from_trap() == 0x80);
    CHECK(csrs.privilege() == cpu::PrivilegeLevel::User);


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
    CHECK(cpu::ALU::execute(cpu::Opcode::Mul, 21, 4) == 84);
    CHECK(cpu::ALU::execute(cpu::Opcode::Div, 21, 4) == 5);
    CHECK(cpu::ALU::execute(cpu::Opcode::Rem, 21, 4) == 1);
    CHECK(cpu::ALU::execute(cpu::Opcode::Divu, 123, 0) == ~u64{0});
    CHECK(cpu::ALU::execute(cpu::Opcode::Remu, 123, 0) == 123);
    CHECK(cpu::ALU::execute(cpu::Opcode::Div, ~u64{0}, 4) == 0);
    CHECK(cpu::ALU::execute(cpu::Opcode::Rem, ~u64{0}, 4) == ~u64{0});
    CHECK(cpu::ALU::execute(cpu::Opcode::Mulw, 21, 4) == 84);

    // The functional interpreter enters an ECALL trap and returns through MRET.
    memory::Memory trap_interpreter_memory(128);
    const std::array<u32, 8> trap_interpreter_program{
        0x00000073U,                              // ECALL
        encode_i(42, 0, 0, 1),                    // resumes here
        0x00100073U,                              // EBREAK
        0, 0, 0, 0, 0,
    };
    for (std::size_t i = 0; i < trap_interpreter_program.size(); ++i)
        trap_interpreter_memory.write32(static_cast<address_t>(i * 4U), trap_interpreter_program[i]);
    trap_interpreter_memory.write32(32, encode_csr(cpu::CSRFile::MEPC, 0, 2, 5));
    trap_interpreter_memory.write32(36, encode_i(4, 5, 0, 5));
    trap_interpreter_memory.write32(40, encode_csr(cpu::CSRFile::MEPC, 5, 1, 0));
    trap_interpreter_memory.write32(44, 0x30200073U);
    cpu::CPU trap_interpreter(trap_interpreter_memory);
    trap_interpreter.csrs().write(cpu::CSRFile::MTVEC, 32);
    trap_interpreter.run(32);
    CHECK(trap_interpreter.halted());
    CHECK(trap_interpreter.registers().read(1) == 42);
    CHECK(trap_interpreter.csrs().last_trap().cause ==
        static_cast<u64>(cpu::TrapCause::EnvironmentCallFromMachine));
    CHECK(trap_interpreter.csrs().read(cpu::CSRFile::MEPC) == 4);
    CHECK(trap_interpreter.csrs().read(cpu::CSRFile::INSTRET) == 6);

    // Interpreter faults are architectural traps, not leaked host exceptions.
    memory::Memory trap_fault_memory(128);
    trap_fault_memory.write32(0, encode_i(256, 0, 3, 1, 0x03)); // LD outside memory
    trap_fault_memory.write32(4, 0x00100073U);                 // EBREAK after return
    trap_fault_memory.write32(32, encode_csr(cpu::CSRFile::MEPC, 0, 2, 5));
    trap_fault_memory.write32(36, encode_i(4, 5, 0, 5));
    trap_fault_memory.write32(40, encode_csr(cpu::CSRFile::MEPC, 5, 1, 0));
    trap_fault_memory.write32(44, 0x30200073U);
    cpu::CPU faulting_interpreter(trap_fault_memory);
    faulting_interpreter.csrs().write(cpu::CSRFile::MTVEC, 32);
    faulting_interpreter.run(16);
    CHECK(faulting_interpreter.halted());
    CHECK(faulting_interpreter.csrs().last_trap().cause ==
        static_cast<u64>(cpu::TrapCause::LoadAccessFault));
    CHECK(faulting_interpreter.csrs().last_trap().value == 256);
    CHECK(faulting_interpreter.csrs().read(cpu::CSRFile::MEPC) == 4);

    memory::Memory misaligned_memory(128);
    misaligned_memory.write32(0, encode_i(1, 0, 2, 1, 0x03)); // LW from address 1
    misaligned_memory.write32(4, 0x00100073U);
    misaligned_memory.write32(32, encode_csr(cpu::CSRFile::MEPC, 0, 2, 5));
    misaligned_memory.write32(36, encode_i(4, 5, 0, 5));
    misaligned_memory.write32(40, encode_csr(cpu::CSRFile::MEPC, 5, 1, 0));
    misaligned_memory.write32(44, 0x30200073U);
    cpu::CPU misaligned_interpreter(misaligned_memory);
    misaligned_interpreter.csrs().write(cpu::CSRFile::MTVEC, 32);
    misaligned_interpreter.run(16);
    CHECK(misaligned_interpreter.halted());
    CHECK(misaligned_interpreter.csrs().last_trap().cause ==
        static_cast<u64>(cpu::TrapCause::LoadAddressMisaligned));
    CHECK(misaligned_interpreter.csrs().last_trap().value == 1);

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
    simulation::TraceRecorder pipeline_trace;
    pipeline.set_trace_recorder(&pipeline_trace);
    pipeline.run(100);
    CHECK(pipeline.halted());
    CHECK(pipeline.drained());
    bool saw_pipeline_retire = false;
    bool saw_pipeline_read = false;
    bool saw_pipeline_write = false;
    for (const auto& event : pipeline_trace.events()) {
        saw_pipeline_retire = saw_pipeline_retire || event.event == "retire";
        saw_pipeline_read = saw_pipeline_read || event.event == "memory_read";
        saw_pipeline_write = saw_pipeline_write || event.event == "memory_write";
    }
    CHECK(saw_pipeline_retire && saw_pipeline_read && saw_pipeline_write);
    CHECK(pipeline.read_register(3) == 19);
    CHECK(pipeline.read_register(4) == 19);
    CHECK(pipeline.read_register(5) == 20);
    CHECK(pipeline.read_register(6) == 0);
    CHECK(pipeline.read_register(7) == 21);
    CHECK(pipeline.statistics().data_stalls >= 1);
    CHECK(pipeline.statistics().control_flushes >= 1);
    CHECK(pipeline.statistics().retired == 9);

    // Illegal instruction traps are handled architecturally by the pipeline.
    memory::Memory trap_pipeline_memory(128);
    trap_pipeline_memory.write32(0, 0xFFFFFFFFU);
    trap_pipeline_memory.write32(4, encode_i(42, 0, 0, 1));
    trap_pipeline_memory.write32(8, 0x00100073U);
    trap_pipeline_memory.write32(32, encode_csr(cpu::CSRFile::MEPC, 0, 2, 5));
    trap_pipeline_memory.write32(36, encode_i(4, 5, 0, 5));
    trap_pipeline_memory.write32(40, encode_csr(cpu::CSRFile::MEPC, 5, 1, 0));
    trap_pipeline_memory.write32(44, 0x30200073U);
    cpu::PipelineCPU trap_pipeline(trap_pipeline_memory);
    trap_pipeline.csrs().write(cpu::CSRFile::MTVEC, 32);
    trap_pipeline.run(100);
    CHECK(trap_pipeline.halted() && trap_pipeline.drained());
    CHECK(trap_pipeline.read_register(1) == 42);
    CHECK(trap_pipeline.statistics().traps == 1);
    CHECK(trap_pipeline.csrs().last_trap().cause ==
        static_cast<u64>(cpu::TrapCause::IllegalInstruction));
    CHECK(trap_pipeline.csrs().last_trap().pc == 0);
    CHECK(trap_pipeline.csrs().last_trap().value == 0xFFFFFFFFU);
    CHECK(trap_pipeline.csrs().read(cpu::CSRFile::MEPC) == 4);

    // Pipeline load faults flush younger work and resume through mtvec/MRET.
    memory::Memory pipeline_fault_memory(128);
    pipeline_fault_memory.write32(0, encode_i(256, 0, 3, 1, 0x03)); // LD beyond RAM
    pipeline_fault_memory.write32(4, 0x00100073U);
    pipeline_fault_memory.write32(32, encode_csr(cpu::CSRFile::MEPC, 0, 2, 5));
    pipeline_fault_memory.write32(36, encode_i(4, 5, 0, 5));
    pipeline_fault_memory.write32(40, encode_csr(cpu::CSRFile::MEPC, 5, 1, 0));
    pipeline_fault_memory.write32(44, 0x30200073U);
    cpu::PipelineCPU faulting_pipeline(pipeline_fault_memory);
    faulting_pipeline.csrs().write(cpu::CSRFile::MTVEC, 32);
    faulting_pipeline.run(100);
    CHECK(faulting_pipeline.halted() && faulting_pipeline.drained());
    CHECK(faulting_pipeline.statistics().traps == 1);
    CHECK(faulting_pipeline.csrs().last_trap().cause ==
        static_cast<u64>(cpu::TrapCause::LoadAccessFault));
    CHECK(faulting_pipeline.csrs().last_trap().value == 256);

    memory::Memory pipeline_misaligned_load_memory(128);
    pipeline_misaligned_load_memory.write32(0, encode_i(1, 0, 3, 1, 0x03)); // Misaligned LD
    pipeline_misaligned_load_memory.write32(4, 0x00100073U);
    pipeline_misaligned_load_memory.write32(32, encode_csr(cpu::CSRFile::MEPC, 0, 2, 5));
    pipeline_misaligned_load_memory.write32(36, encode_i(4, 5, 0, 5));
    pipeline_misaligned_load_memory.write32(40, encode_csr(cpu::CSRFile::MEPC, 5, 1, 0));
    pipeline_misaligned_load_memory.write32(44, 0x30200073U);
    cpu::PipelineCPU misaligned_load_pipeline(pipeline_misaligned_load_memory);
    misaligned_load_pipeline.csrs().write(cpu::CSRFile::MTVEC, 32);
    misaligned_load_pipeline.run(100);
    CHECK(misaligned_load_pipeline.halted() && misaligned_load_pipeline.drained());
    CHECK(misaligned_load_pipeline.csrs().last_trap().cause ==
        static_cast<u64>(cpu::TrapCause::LoadAddressMisaligned));
    CHECK(misaligned_load_pipeline.csrs().last_trap().value == 1);

    // With C enabled, a JAL may legally target a halfword-aligned address.
    memory::Memory pipeline_misaligned_jump_memory(128);
    pipeline_misaligned_jump_memory.write32(0, encode_j(6, 0));
    pipeline_misaligned_jump_memory.write16(4, 0x0001U); // C.NOP at PC=4
    pipeline_misaligned_jump_memory.write16(6, 0x9002U); // C.EBREAK at PC=6
    cpu::PipelineCPU misaligned_jump_pipeline(pipeline_misaligned_jump_memory);
    misaligned_jump_pipeline.run(100);
    CHECK(misaligned_jump_pipeline.halted() && misaligned_jump_pipeline.drained());
    CHECK(!misaligned_jump_pipeline.csrs().last_trap().valid);

    // A taken direct jump to unmapped memory becomes an instruction access trap.
    memory::Memory pipeline_fetch_fault_memory(16);
    pipeline_fetch_fault_memory.write32(0, encode_j(64, 0));
    pipeline_fetch_fault_memory.write32(8, encode_i(42, 0, 0, 1));
    pipeline_fetch_fault_memory.write32(12, 0x00100073U);
    cpu::PipelineCPU fetch_fault_pipeline(pipeline_fetch_fault_memory);
    fetch_fault_pipeline.csrs().write(cpu::CSRFile::MTVEC, 8);
    fetch_fault_pipeline.run(100);
    CHECK(fetch_fault_pipeline.halted() && fetch_fault_pipeline.drained());
    CHECK(fetch_fault_pipeline.read_register(1) == 42);
    CHECK(fetch_fault_pipeline.statistics().traps == 1);
    CHECK(fetch_fault_pipeline.csrs().last_trap().cause ==
        static_cast<u64>(cpu::TrapCause::InstructionAccessFault));

    // Cache miss latency is reflected as real pipeline stall cycles.
    memory::Memory cached_program_memory(256);
    const std::array<u32, 5> cached_program{
        encode_i(42, 0, 0, 1),
        encode_s(128, 1, 0, 2),
        encode_i(128, 0, 2, 2, 0x03),
        encode_i(1, 2, 0, 3),
        0x00100073U
    };
    for (std::size_t i = 0; i < cached_program.size(); ++i)
        cached_program_memory.write32(static_cast<address_t>(i * 4U), cached_program[i]);
    memory::CacheConfig pipeline_cache_config;
    pipeline_cache_config.capacity_bytes = 32;
    pipeline_cache_config.line_size = 16;
    pipeline_cache_config.associativity = 1;
    pipeline_cache_config.hit_latency = 1;
    pipeline_cache_config.miss_latency = 10;
    memory::Cache pipeline_data_cache(cached_program_memory, pipeline_cache_config,
        memory::CachePolicy::DirectMapped, memory::ReplacementPolicy::LRU);
    cpu::PipelineCPU cached_pipeline(cached_program_memory, pipeline_data_cache);
    cached_pipeline.run(500);
    CHECK(cached_pipeline.halted() && cached_pipeline.drained());
    CHECK(cached_pipeline.read_register(2) == 42);
    CHECK(cached_pipeline.read_register(3) == 43);
    CHECK(cached_program_memory.read32(128) == 42);
    CHECK(cached_pipeline.statistics().memory_stall_cycles >= 18);
    CHECK(cached_pipeline.statistics().data_stalls >= 1);
    CHECK(pipeline_data_cache.statistics().misses >= 2);

    // Differential RV64I pipeline coverage: run the same straight-line program
    // through the reference interpreter and the five-stage pipeline.
    memory::Memory reference_memory(2048);
    memory::Memory pipeline_memory(2048);
    std::vector<u32> coverage_program{
        encode_i(-7, 0, 0, 1),                    // ADDI
        encode_i(3, 0, 0, 2),                     // ADDI
        encode_i(-5, 1, 2, 3),                    // SLTI
        encode_i(-5, 1, 3, 4),                    // SLTIU
        encode_i(0x55, 1, 4, 5),                  // XORI
        encode_i(0x55, 1, 6, 6),                  // ORI
        encode_i(0x55, 1, 7, 7),                  // ANDI
        encode_i(3, 1, 1, 8),                     // SLLI
        encode_i(3, 1, 5, 9),                     // SRLI
        encode_i(0x403, 1, 5, 10),                // SRAI
        encode_r(0, 2, 1, 0, 11),                 // ADD
        encode_r(0x20, 2, 1, 0, 12),              // SUB
        encode_r(0, 2, 1, 1, 13),                 // SLL
        encode_r(0, 2, 1, 2, 14),                 // SLT
        encode_r(0, 2, 1, 3, 15),                 // SLTU
        encode_r(0, 2, 1, 4, 16),                 // XOR
        encode_r(0, 2, 1, 5, 17),                 // SRL
        encode_r(0x20, 2, 1, 5, 18),              // SRA
        encode_r(0, 2, 1, 6, 19),                 // OR
        encode_r(0, 2, 1, 7, 20),                 // AND
        encode_i(5, 1, 0, 21, 0x1B),              // ADDIW
        encode_i(3, 1, 1, 22, 0x1B),              // SLLIW
        encode_i(3, 1, 5, 23, 0x1B),              // SRLIW
        encode_i(0x403, 1, 5, 24, 0x1B),          // SRAIW
        encode_r(0, 2, 1, 0, 25, 0x3B),           // ADDW
        encode_r(0x20, 2, 1, 0, 26, 0x3B),        // SUBW
        encode_r(0, 2, 1, 1, 27, 0x3B),           // SLLW
        encode_r(0, 2, 1, 5, 28, 0x3B),           // SRLW
        encode_r(0x20, 2, 1, 5, 29, 0x3B),        // SRAW
        encode_i(512, 0, 0, 30),                  // data base
        encode_s(0, 1, 30, 0),                    // SB
        encode_s(2, 1, 30, 1),                    // SH
        encode_s(4, 1, 30, 2),                    // SW
        encode_s(8, 1, 30, 3),                    // SD
        encode_i(0, 30, 0, 5, 0x03),              // LB
        encode_i(0, 30, 4, 6, 0x03),              // LBU
        encode_i(2, 30, 1, 7, 0x03),              // LH
        encode_i(2, 30, 5, 8, 0x03),              // LHU
        encode_i(4, 30, 2, 9, 0x03),              // LW
        encode_i(4, 30, 6, 10, 0x03),             // LWU
        encode_i(8, 30, 3, 11, 0x03),             // LD
        encode_i(0, 0, 0, 12),                    // clear branch sentinels
        encode_i(0, 0, 0, 13),
        encode_i(0, 0, 0, 14),
        encode_i(0, 0, 0, 15),
        encode_i(0, 0, 0, 16),
        encode_i(0, 0, 0, 17),
        encode_i(0, 0, 0, 19),
        encode_i(0, 0, 0, 24),
        encode_i(0, 0, 0, 25),
        encode_b(8, 2, 1, 0),                     // BEQ (not taken)
        encode_i(1, 0, 0, 12),                    // executes
        encode_b(8, 2, 1, 1),                     // BNE (taken)
        encode_i(99, 0, 0, 13),                   // flushed
        encode_b(8, 2, 1, 4),                     // BLT (taken)
        encode_i(99, 0, 0, 14),                   // flushed
        encode_b(8, 2, 1, 5),                     // BGE (not taken)
        encode_i(1, 0, 0, 15),                    // executes
        encode_b(8, 2, 1, 6),                     // BLTU (not taken)
        encode_i(1, 0, 0, 16),                    // executes
        encode_b(8, 2, 1, 7),                     // BGEU (taken)
        encode_i(99, 0, 0, 17),                   // flushed
        encode_j(8, 18),                          // JAL skips one instruction
        encode_i(99, 0, 0, 19),                   // flushed
        encode_i(7, 0, 0, 20),
        encode_u(0, 22, 0x17),                    // AUIPC x22, 0
        encode_i(16, 22, 0, 22),                  // target skips the following instruction
        encode_i(0, 22, 0, 23, 0x67),             // JALR
        encode_i(99, 0, 0, 24),                   // flushed
        encode_i(42, 0, 0, 25),
        encode_u(0x12345000, 26, 0x37),           // LUI
        0x0000000FU,                              // FENCE
        0x00100073U                               // EBREAK
    };
    for (std::size_t i = 0; i < coverage_program.size(); ++i) {
        const address_t pc = static_cast<address_t>(i * 4U);
        reference_memory.write32(pc, coverage_program[i]);
        pipeline_memory.write32(pc, coverage_program[i]);
    }
    cpu::CPU reference_core(reference_memory);
    cpu::PipelineCPU coverage_pipeline(pipeline_memory);
    reference_core.run(coverage_program.size() + 1U);
    coverage_pipeline.run(coverage_program.size() * 4U);
    CHECK(reference_core.halted());
    CHECK(coverage_pipeline.halted() && coverage_pipeline.drained());
    for (u8 index = 0; index < 32; ++index)
        CHECK(coverage_pipeline.read_register(index) == reference_core.registers().read(index));
    CHECK(coverage_pipeline.read_register(12) == 1);  // BEQ not taken
    CHECK(coverage_pipeline.read_register(13) == 0);  // BNE taken
    CHECK(coverage_pipeline.read_register(14) == 0);  // BLT taken
    CHECK(coverage_pipeline.read_register(15) == 1);  // BGE not taken
    CHECK(coverage_pipeline.read_register(16) == 1);  // BLTU not taken
    CHECK(coverage_pipeline.read_register(17) == 0);  // BGEU taken
    CHECK(coverage_pipeline.read_register(18) != 0); // JAL link
    CHECK(coverage_pipeline.read_register(19) == 0);  // JAL flush
    CHECK(coverage_pipeline.read_register(20) == 7);
    CHECK(coverage_pipeline.read_register(23) != 0);  // JALR link
    CHECK(coverage_pipeline.read_register(24) == 0);  // JALR flush
    CHECK(coverage_pipeline.read_register(25) == 42);
    CHECK(coverage_pipeline.read_register(26) == 0x12345000ULL); // LUI
    CHECK(coverage_pipeline.predictor_statistics().predictions >= 6);
    CHECK(coverage_pipeline.predictor_statistics().correct > 0);
    CHECK(coverage_pipeline.predictor_statistics().incorrect > 0);
    for (address_t offset = 512; offset < 528; ++offset)
        CHECK(pipeline_memory.read8(offset) == reference_memory.read8(offset));

    // End-to-end RV64A decode/execute through the functional CPU and coherent memory.
    const auto encode_amo = [](u8 funct5, u8 rs2, u8 rs1, u8 funct3, u8 rd) {
        return (static_cast<u32>(funct5) << 27U) |
            (static_cast<u32>(rs2) << 20U) |
            (static_cast<u32>(rs1) << 15U) |
            (static_cast<u32>(funct3) << 12U) |
            (static_cast<u32>(rd) << 7U) | 0x2FU;
    };
    memory::Memory atomic_cpu_memory(1024);
    atomic_cpu_memory.write32(512, 5);
    const std::array<u32, 6> atomic_program{
        encode_i(512, 0, 0, 1),                    // data pointer
        encode_i(2, 0, 0, 2),                      // operand
        encode_amo(0b00010, 0, 1, 2, 3),            // LR.W x3, (x1)
        encode_amo(0b00011, 2, 1, 2, 4),            // SC.W x4, x2, (x1)
        encode_amo(0b00000, 2, 1, 2, 5),            // AMOADD.W x5, x2, (x1)
        0x00100073U
    };
    for (std::size_t i = 0; i < atomic_program.size(); ++i)
        atomic_cpu_memory.write32(static_cast<address_t>(i * 4U), atomic_program[i]);
    memory::CoherentMemory atomic_coherence(atomic_cpu_memory, 1);
    cpu::CPU atomic_cpu(atomic_cpu_memory, atomic_coherence, 0);
    atomic_cpu.run(16);
    CHECK(atomic_cpu.halted());
    CHECK(atomic_cpu.registers().read(3) == 5);
    CHECK(atomic_cpu.registers().read(4) == 0);
    CHECK(atomic_cpu.registers().read(5) == 2);
    CHECK(atomic_coherence.read32(0, 512) == 4);
    CHECK((atomic_cpu.csrs().read(cpu::CSRFile::MISA) & 1U) != 0);

    memory::Memory atomic_pipeline_memory(1024);
    atomic_pipeline_memory.write32(512, 5);
    for (std::size_t i = 0; i < atomic_program.size(); ++i)
        atomic_pipeline_memory.write32(static_cast<address_t>(i * 4U), atomic_program[i]);
    memory::CoherentMemory atomic_pipeline_coherence(atomic_pipeline_memory, 1);
    cpu::PipelineCPU atomic_pipeline(atomic_pipeline_memory, atomic_pipeline_coherence, 0);
    atomic_pipeline.run(100);
    CHECK(atomic_pipeline.halted() && atomic_pipeline.drained());
    CHECK(atomic_pipeline.read_register(3) == 5);
    CHECK(atomic_pipeline.read_register(4) == 0);
    CHECK(atomic_pipeline.read_register(5) == 2);
    CHECK(atomic_pipeline_coherence.read32(0, 512) == 4);

    // Two deterministic round-robin cores contend on LR/SC and both complete
    // one increment without losing an update.
    memory::Memory multicore_memory(1024);
    multicore_memory.write64(512, 0);
    const std::array<u32, 6> multicore_program{
        encode_i(512, 0, 0, 1),
        encode_amo(0b00010, 0, 1, 3, 2),            // LR.D x2, (x1)
        encode_i(1, 2, 0, 2),                      // ADDI x2, x2, 1
        encode_amo(0b00011, 2, 1, 3, 3),            // SC.D x3, x2, (x1)
        encode_b(-12, 0, 3, 1),                    // BNE x3, x0, retry
        0x00100073U
    };
    for (std::size_t i = 0; i < multicore_program.size(); ++i)
        multicore_memory.write32(static_cast<address_t>(i * 4U), multicore_program[i]);
    cpu::MulticoreSystem multicore(multicore_memory, 2, 4, 16);
    multicore.set_entry_point(0, 0);
    multicore.set_entry_point(1, 0);
    multicore.run(100);
    CHECK(multicore.halted());
    CHECK(multicore.core_count() == 2);
    CHECK(multicore_memory.read64(512) == 2);
    CHECK(multicore.statistics().instructions >= 16);
    CHECK(multicore.statistics().cycles > 0);
    CHECK(multicore.coherent_memory().statistics(0).atomic_operations >= 2);
    CHECK(multicore.coherent_memory().statistics(1).atomic_operations >= 2);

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
    // Two resident warps execute a 32-bit SIMT program in lockstep.
    gpu::GPU compute_gpu(2);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane) {
        compute_gpu.warp(0).lane(lane).write_register(1, static_cast<u32>(lane));
        compute_gpu.warp(1).lane(lane).write_register(1, static_cast<u32>(lane * 2U));
    }
    compute_gpu.warp(0).set_active(3, false);
    const std::vector<gpu::Instruction> gpu_program{
        {gpu::Opcode::AddImmediate, 2, 1, 0, 10},
        {gpu::Opcode::Multiply, 3, 1, 2, 0},
        {gpu::Opcode::MoveImmediate, 0, 0, 0, 99}, // x0 remains immutable.
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    compute_gpu.run(gpu_program, 8);
    CHECK(compute_gpu.cycles() == 4);
    CHECK(compute_gpu.statistics().instructions == 4);
    CHECK(compute_gpu.statistics().active_lane_operations == 252);
    CHECK(compute_gpu.warp(0).lane(31).read_register(2) == 41);
    CHECK(compute_gpu.warp(0).lane(31).read_register(3) == 1271);
    CHECK(compute_gpu.warp(1).lane(31).read_register(2) == 72);
    CHECK(compute_gpu.warp(1).lane(31).read_register(3) == 4464);
    CHECK(compute_gpu.warp(0).lane(3).read_register(2) == 0); // Inactive lane did not execute.
    CHECK(compute_gpu.warp(0).lane(0).read_register(0) == 0);
    CHECK(compute_gpu.warp(1).complete());
    compute_gpu.reset();
    check_error([&] { compute_gpu.run(gpu_program, 1); });
    CHECK(compute_gpu.cycles() == 1); // A cycle limit stops before the next issue.



    // Divergent lanes execute serialized paths, then reconverge with the original mask.
    gpu::GPU divergent_gpu(1);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        divergent_gpu.warp(0).lane(lane).write_register(1, static_cast<u32>(lane));
    const std::vector<gpu::Instruction> divergent_program{
        {gpu::Opcode::BranchIfZero, 0, 1, 0, 3, 4},
        {gpu::Opcode::AddImmediate, 2, 1, 0, 10},
        {gpu::Opcode::Jump, 0, 0, 0, 4},
        {gpu::Opcode::AddImmediate, 2, 1, 0, 20},
        {gpu::Opcode::AddImmediate, 3, 2, 0, 1},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    divergent_gpu.run(divergent_program, 16);
    CHECK(divergent_gpu.cycles() == 6);
    CHECK(divergent_gpu.statistics().instructions == 6);
    CHECK(divergent_gpu.statistics().warp_instructions == 6);
    CHECK(divergent_gpu.statistics().divergent_branches == 1);
    CHECK(divergent_gpu.statistics().active_lane_operations == 128);
    CHECK(divergent_gpu.warp(0).lane(0).read_register(2) == 20);
    CHECK(divergent_gpu.warp(0).lane(0).read_register(3) == 21);
    CHECK(divergent_gpu.warp(0).lane(1).read_register(2) == 11);
    CHECK(divergent_gpu.warp(0).lane(1).read_register(3) == 12);
    CHECK(divergent_gpu.warp(0).lane(31).read_register(2) == 41);
    CHECK(divergent_gpu.warp(0).lane(31).read_register(3) == 42);
    CHECK(divergent_gpu.warp(0).complete());

    // Nested divergence preserves both inner and outer reconvergence masks.
    gpu::GPU nested_divergent_gpu(1);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane) {
        nested_divergent_gpu.warp(0).lane(lane).write_register(1, static_cast<u32>(lane));
        nested_divergent_gpu.warp(0).lane(lane).write_register(2, static_cast<u32>(lane % 2U));
    }
    const std::vector<gpu::Instruction> nested_divergent_program{
        {gpu::Opcode::BranchIfZero, 0, 1, 0, 6, 8},
        {gpu::Opcode::BranchIfZero, 0, 2, 0, 4, 6},
        {gpu::Opcode::AddImmediate, 3, 1, 0, 1},
        {gpu::Opcode::Jump, 0, 0, 0, 6},
        {gpu::Opcode::AddImmediate, 3, 1, 0, 2},
        {gpu::Opcode::Jump, 0, 0, 0, 6},
        {gpu::Opcode::AddImmediate, 4, 3, 0, 10},
        {gpu::Opcode::Jump, 0, 0, 0, 8},
        {gpu::Opcode::AddImmediate, 5, 4, 0, 1},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    nested_divergent_gpu.run(nested_divergent_program, 32);
    CHECK(nested_divergent_gpu.statistics().divergent_branches == 2);
    CHECK(nested_divergent_gpu.warp(0).lane(0).read_register(5) == 11);
    CHECK(nested_divergent_gpu.warp(0).lane(1).read_register(5) == 13);
    CHECK(nested_divergent_gpu.warp(0).lane(2).read_register(5) == 15);
    CHECK(nested_divergent_gpu.warp(0).complete());

    // Shared GPU memory uses per-lane 64-bit addresses and 128-byte coalescing sectors.
    memory::Memory gpu_shared_memory(1024);
    gpu::GPU memory_gpu(1);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane) {
        memory_gpu.warp(0).lane(lane).write_address_register(1, lane * 4U);
        memory_gpu.warp(0).lane(lane).write_register(2, static_cast<u32>(lane + 100U));
    }
    memory_gpu.warp(0).lane(0).write_address_register(0, 999);
    CHECK(memory_gpu.warp(0).lane(0).read_address_register(0) == 0);
    const std::vector<gpu::Instruction> memory_gpu_program{
        {gpu::Opcode::Store32, 0, 1, 2, 0},
        {gpu::Opcode::Load32, 3, 1, 0, 0},
        {gpu::Opcode::AddImmediate, 4, 3, 0, 1},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    memory_gpu.run(memory_gpu_program, gpu_shared_memory, 8);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane) {
        CHECK(gpu_shared_memory.read32(lane * 4U) == lane + 100U);
        CHECK(memory_gpu.warp(0).lane(lane).read_register(3) == lane + 100U);
        CHECK(memory_gpu.warp(0).lane(lane).read_register(4) == lane + 101U);
    }
    CHECK(memory_gpu.statistics().memory_operations == 64);
    CHECK(memory_gpu.statistics().memory_transactions == 2);
    CHECK(memory_gpu.statistics().memory_bank_conflicts == 0);

    // Cache-backed GPU global loads propagate cache latency into warp issue
    // stalls while preserving lane results and transaction accounting.
    memory::Memory gpu_cache_backing(512);
    gpu_cache_backing.write32(64, 0xA1B2C3D4U);
    memory::CacheConfig gpu_cache_config;
    gpu_cache_config.capacity_bytes = 128;
    gpu_cache_config.line_size = 64;
    gpu_cache_config.associativity = 2;
    gpu_cache_config.hit_latency = 1;
    gpu_cache_config.miss_latency = 6;
    memory::Cache gpu_data_cache(gpu_cache_backing, gpu_cache_config);
    gpu::GPU cached_gpu(1);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        cached_gpu.warp(0).lane(lane).write_address_register(1, 64);
    simulation::TraceRecorder cache_gpu_trace;
    cached_gpu.set_trace_recorder(&cache_gpu_trace);
    cached_gpu.run({{gpu::Opcode::Load32, 2, 1, 0, 0},
                    {gpu::Opcode::Halt, 0, 0, 0, 0}}, gpu_data_cache, 20);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        CHECK(cached_gpu.warp(0).lane(lane).read_register(2) == 0xA1B2C3D4U);
    CHECK(cached_gpu.statistics().memory_transactions == 1);
    CHECK(cached_gpu.statistics().cache_reads == 32);
    CHECK(cached_gpu.statistics().cache_misses == 1);
    CHECK(cached_gpu.statistics().cache_hits == 31);
    CHECK(cached_gpu.statistics().cache_stall_cycles == 5);
    CHECK(cached_gpu.statistics().memory_stall_cycles == 5);
    CHECK(cached_gpu.cycles() == 7);
    bool saw_cache_stall = false;
    for (const auto& event : cache_gpu_trace.events())
        saw_cache_stall = saw_cache_stall || event.event == "cache_stall";
    CHECK(saw_cache_stall);

    // The same warp memory path can traverse private L1 and shared L2 levels.
    memory::Memory gpu_hierarchy_backing(512);
    gpu_hierarchy_backing.write32(128, 0x55667788U);
    memory::CacheConfig gpu_l1_config;
    gpu_l1_config.capacity_bytes = 64;
    gpu_l1_config.line_size = 16;
    gpu_l1_config.associativity = 1;
    gpu_l1_config.hit_latency = 1;
    gpu_l1_config.miss_latency = 2;
    memory::CacheConfig gpu_l2_config;
    gpu_l2_config.capacity_bytes = 128;
    gpu_l2_config.line_size = 32;
    gpu_l2_config.associativity = 1;
    gpu_l2_config.hit_latency = 3;
    gpu_l2_config.miss_latency = 5;
    memory::CacheHierarchy gpu_hierarchy(gpu_hierarchy_backing, 1,
        gpu_l1_config, gpu_l2_config, 20);
    gpu::GPU hierarchy_gpu(1);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        hierarchy_gpu.warp(0).lane(lane).write_address_register(1, 128);
    hierarchy_gpu.run({{gpu::Opcode::Load32, 2, 1, 0, 0},
                       {gpu::Opcode::Halt, 0, 0, 0, 0}}, gpu_hierarchy, 0, 40);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        CHECK(hierarchy_gpu.warp(0).lane(lane).read_register(2) == 0x55667788U);
    CHECK(hierarchy_gpu.statistics().cache_l1_misses == 1);
    CHECK(hierarchy_gpu.statistics().cache_l1_hits == 31);
    CHECK(hierarchy_gpu.statistics().cache_l2_misses == 1);
    CHECK(hierarchy_gpu.statistics().cache_memory_reads == 1);
    CHECK(hierarchy_gpu.statistics().cache_stall_cycles == 26);

    // Strided accesses mapping distinct words to one of 32 banks conflict.
    memory::Memory bank_memory(4096);
    gpu::GPU bank_gpu(1);
    simulation::TraceRecorder gpu_trace;
    bank_gpu.set_trace_recorder(&gpu_trace);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane) {
        bank_gpu.warp(0).lane(lane).write_address_register(1, lane * 128U);
        bank_gpu.warp(0).lane(lane).write_register(2, static_cast<u32>(lane + 1U));
    }
    bank_gpu.run({{gpu::Opcode::Store32, 0, 1, 2, 0},
                  {gpu::Opcode::Halt, 0, 0, 0, 0}}, bank_memory, 40);
    CHECK(bank_gpu.statistics().memory_bank_conflicts == 31);
    CHECK(bank_gpu.statistics().memory_transactions == 32);
    CHECK(bank_gpu.statistics().memory_stall_cycles == 31);
    CHECK(gpu_trace.size() == 3);
    CHECK(gpu_trace.events()[0].event == "warp_issue");
    CHECK(gpu_trace.events()[1].event == "bank_conflict");
    CHECK(gpu_trace.events()[1].value == 31);
    CHECK(bank_gpu.cycles() == 33);
    CHECK(bank_gpu.statistics().bank_conflict_stall_cycles == 31);

    // Two ports per bank service two distinct words per cycle.
    gpu::GPU dual_port_gpu(1);
    dual_port_gpu.set_shared_memory_banks(32);
    dual_port_gpu.set_shared_memory_bank_ports(2);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        dual_port_gpu.warp(0).lane(lane).write_address_register(1, lane * 128U);
    dual_port_gpu.run({{gpu::Opcode::Load32, 2, 1, 0, 0},
                       {gpu::Opcode::Halt, 0, 0, 0, 0}}, bank_memory, 30);
    CHECK(dual_port_gpu.statistics().memory_bank_conflicts == 15);
    CHECK(dual_port_gpu.statistics().bank_conflict_stall_cycles == 15);
    CHECK(dual_port_gpu.cycles() == 17);

    // A single warp issue slot is shared fairly between resident warps.
    gpu::GPU narrow_issue_gpu(2);
    narrow_issue_gpu.set_warp_issue_width(1);
    narrow_issue_gpu.run({{gpu::Opcode::AddImmediate, 1, 0, 0, 1},
                          {gpu::Opcode::Halt, 0, 0, 0, 0}}, 8);
    CHECK(narrow_issue_gpu.cycles() == 4);
    CHECK(narrow_issue_gpu.statistics().warp_instructions == 4);
    CHECK(narrow_issue_gpu.warp(0).lane(0).read_register(1) == 1);
    CHECK(narrow_issue_gpu.warp(1).lane(0).read_register(1) == 1);

    check_error([&] {
        gpu::GPU invalid_banks(1);
        invalid_banks.set_shared_memory_banks(0);
    });
    check_error([&] {
        gpu::GPU invalid_ports(1);
        invalid_ports.set_shared_memory_bank_ports(0);
    });
    check_error([&] {
        gpu::GPU no_memory_gpu(1);
        no_memory_gpu.run({{gpu::Opcode::Load32, 1, 2, 0, 0}}, 4);
    });

    // RV64F arithmetic, comparisons, NaN-boxed loads, and stores in the
    // functional interpreter. This is the implemented arithmetic subset;
    // conversions, rounding-mode control, and accrued fflags remain future work.
    const auto encode_fp = [](u8 funct7, u8 rs2, u8 rs1, u8 funct3, u8 rd) {
        return (static_cast<u32>(funct7) << 25U) |
            (static_cast<u32>(rs2) << 20U) |
            (static_cast<u32>(rs1) << 15U) |
            (static_cast<u32>(funct3) << 12U) |
            (static_cast<u32>(rd) << 7U) | 0x53U;
    };
    const auto encode_fp_store = [](int immediate, int rs2, int rs1, int funct3) {
        const u32 value = static_cast<u32>(immediate);
        return ((value >> 5U) & 0x7FU) << 25U |
            (static_cast<u32>(rs2) << 20U) |
            (static_cast<u32>(rs1) << 15U) |
            (static_cast<u32>(funct3) << 12U) |
            (value & 0x1FU) << 7U | 0x27U;
    };
    memory::Memory fp_memory(1024);
    const std::array<u32, 7> fp_program{
        encode_i(256, 0, 0, 1),
        encode_fp(0x00, 2, 1, 0, 3),              // FADD.S f3, f1, f2
        encode_fp(0x14, 2, 1, 0, 4),              // FMIN.S f4, f1, f2
        encode_fp(0x50, 2, 1, 2, 5),              // FEQ.S x5, f1, f2
        encode_fp_store(0, 3, 1, 2),              // FSW f3, 0(x1)
        (0U << 20U) | (1U << 15U) | (2U << 12U) | (6U << 7U) | 0x07U, // FLW f6, 0(x1)
        0x00100073U
    };
    for (std::size_t i = 0; i < fp_program.size(); ++i)
        fp_memory.write32(static_cast<address_t>(i * 4U), fp_program[i]);
    cpu::CPU fp_cpu(fp_memory);
    fp_cpu.write_fp_register(1, cpu::FPU::box_single(std::bit_cast<u32>(1.5F)));
    fp_cpu.write_fp_register(2, cpu::FPU::box_single(std::bit_cast<u32>(2.25F)));
    fp_cpu.run(20);
    CHECK(fp_cpu.halted());
    CHECK(std::bit_cast<float>(cpu::FPU::unbox_single(fp_cpu.read_fp_register(3))) == 3.75F);
    CHECK(std::bit_cast<float>(cpu::FPU::unbox_single(fp_cpu.read_fp_register(4))) == 1.5F);
    CHECK(fp_cpu.registers().read(5) == 0);
    CHECK(fp_memory.read32(256) == std::bit_cast<u32>(3.75F));
    CHECK(fp_cpu.read_fp_register(6) == fp_cpu.read_fp_register(3));

    memory::Memory fp64_memory(128);
    fp64_memory.write32(0, encode_fp(0x01, 2, 1, 0, 3)); // FADD.D f3, f1, f2
    fp64_memory.write32(4, 0x00100073U);
    cpu::CPU fp64_cpu(fp64_memory);
    fp64_cpu.write_fp_register(1, std::bit_cast<u64>(1.25));
    fp64_cpu.write_fp_register(2, std::bit_cast<u64>(2.5));
    fp64_cpu.run(4);
    CHECK(std::bit_cast<double>(fp64_cpu.read_fp_register(3)) == 3.75);

    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All RISC-V Labs smoke tests passed.\n";
    return 0;
}
