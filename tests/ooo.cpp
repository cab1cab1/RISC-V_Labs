#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/common/errors.hpp"

#include <iostream>
#include <vector>
#include <utility>

int main() {
    using namespace rvlabs::cpu;
    int failures = 0;
#define CHECK(x) do { if (!(x)) { std::cerr << "CHECK failed: " #x << '\n'; ++failures; } } while (false)

    std::vector<OoInstruction> program{
        {OoOpcode::AddImmediate, 1, 0, 0, 10}, // x1 = 10
        {OoOpcode::AddImmediate, 2, 0, 0, 3},  // x2 = 3
        {OoOpcode::Div, 3, 1, 2, 0},           // slow: x3 = 3
        {OoOpcode::Add, 4, 1, 2, 0},           // independent: x4 = 13
        {OoOpcode::Add, 5, 3, 4, 0},           // waits for x3 and x4
        {OoOpcode::Halt, 0, 0, 0, 0}
    };
    OoOCore core(program);
    core.run(200);
    CHECK(core.halted());
    CHECK(core.read_register(1) == 10);
    CHECK(core.read_register(2) == 3);
    CHECK(core.read_register(3) == 3);
    CHECK(core.read_register(4) == 13);
    CHECK(core.read_register(5) == 16);
    CHECK(core.read_register(0) == 0);
    CHECK(core.statistics().retired == 5);
    CHECK(core.statistics().out_of_order_completions > 0);
    CHECK(core.reorder_buffer_size() == 0);
    CHECK(core.reservation_station_size() == 0);

    // Unsigned division and divide-by-zero follow the RISC-V integer rules.
    OoOCore unsigned_div({
        {OoOpcode::AddImmediate, 1, 0, 0, -1},
        {OoOpcode::AddImmediate, 2, 0, 0, 2},
        {OoOpcode::DivUnsigned, 3, 1, 2, 0},
        {OoOpcode::DivUnsigned, 4, 1, 0, 0},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    unsigned_div.run(100);
    CHECK(unsigned_div.read_register(3) == (static_cast<rvlabs::u64>(-1) / 2));
    CHECK(unsigned_div.read_register(4) == ~rvlabs::u64{0});

    // A retired mapping must not be recycled while an older physical value
    // remains an operand of a waiting younger instruction.
    OoOCore mapping_lifetime({
        {OoOpcode::AddImmediate, 1, 0, 0, 7},
        {OoOpcode::Mul, 2, 0, 0, 0},
        {OoOpcode::Add, 3, 1, 2, 0},
        {OoOpcode::AddImmediate, 1, 0, 0, 99},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    mapping_lifetime.run(100);
    CHECK(mapping_lifetime.read_register(3) == 7);
    CHECK(mapping_lifetime.read_register(1) == 99);

    // Taken branches recover the fetch stream and discard younger wrong-path work.
    OoOCore branch_core({
        {OoOpcode::AddImmediate, 1, 0, 0, 5},
        {OoOpcode::BranchEqual, 0, 1, 0, 5}, // not taken
        {OoOpcode::AddImmediate, 2, 0, 0, 11},
        {OoOpcode::BranchNotEqual, 0, 1, 0, 5}, // taken to instruction 5
        {OoOpcode::AddImmediate, 2, 0, 0, 99}, // squashed
        {OoOpcode::AddImmediate, 3, 2, 0, 1},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    branch_core.run(200);
    CHECK(branch_core.read_register(2) == 11);
    CHECK(branch_core.read_register(3) == 12);
    CHECK(branch_core.statistics().branch_mispredictions == 1);
    CHECK(branch_core.statistics().squashed_instructions >= 1);

    // The OoO frontend now consumes real decoded RV64 instruction words.
    const auto encode_i_raw = [](int immediate, int rs1, int funct3, int rd) {
        return (static_cast<rvlabs::u32>(immediate) & 0xFFFU) << 20U |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (static_cast<rvlabs::u32>(rd) << 7U) | 0x13U;
    };
    const auto encode_j_raw = [](int offset, int rd) {
        const rvlabs::u32 value = static_cast<rvlabs::u32>(offset);
        return ((value >> 20U) & 1U) << 31U |
            ((value >> 1U) & 0x3FFU) << 21U |
            ((value >> 11U) & 1U) << 20U |
            ((value >> 12U) & 0xFFU) << 12U |
            (static_cast<rvlabs::u32>(rd) << 7U) | 0x6FU;
    };
    const auto encode_jalr_raw = [](int immediate, int rs1, int rd) {
        return (static_cast<rvlabs::u32>(immediate) & 0xFFFU) << 20U |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(rd) << 7U) | 0x67U;
    };
    const auto encode_b_raw = [](int offset, int rs2, int rs1, int funct3) {
        const rvlabs::u32 value = static_cast<rvlabs::u32>(offset);
        return ((value >> 12U) & 1U) << 31U |
            ((value >> 5U) & 0x3FU) << 25U |
            (static_cast<rvlabs::u32>(rs2) << 20U) |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            ((value >> 1U) & 0xFU) << 8U |
            ((value >> 11U) & 1U) << 7U | 0x63U;
    };
    const std::vector<rvlabs::u32> encoded_program{
        encode_i_raw(5, 0, 0, 1),
        encode_i_raw(5, 0, 0, 2),
        encode_b_raw(8, 2, 1, 0),                 // BEQ skips the wrong path.
        encode_i_raw(99, 0, 0, 3),
        encode_i_raw(7, 0, 0, 3),
        0x00100073U
    };
    OoOCore decoded_core(OoOCore::decode_rv64(encoded_program));
    decoded_core.run(200);
    CHECK(decoded_core.halted());
    CHECK(decoded_core.read_register(3) == 7);
    CHECK(decoded_core.statistics().branch_mispredictions == 1);
    CHECK(decoded_core.statistics().squashed_instructions >= 1);

    // Decoded RV64M and RV64I word operations cover the complete integer
    // multiply/divide/remainder families, including sign-extension rules.
    const auto encode_r_raw = [](int funct7, int rs2, int rs1, int funct3, int rd, int opcode = 0x33) {
        return (static_cast<rvlabs::u32>(funct7) << 25U) |
            (static_cast<rvlabs::u32>(rs2) << 20U) |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (static_cast<rvlabs::u32>(rd) << 7U) | static_cast<rvlabs::u32>(opcode);
    };
    const auto encode_i_opcode = [](int immediate, int rs1, int funct3, int rd, int opcode) {
        return (static_cast<rvlabs::u32>(immediate) & 0xFFFU) << 20U |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (static_cast<rvlabs::u32>(rd) << 7U) | static_cast<rvlabs::u32>(opcode);
    };
    // RV64F/RV64D execution uses a distinct renamed FP register file.
    const std::vector<rvlabs::u32> fp_arithmetic_program{
        encode_r_raw(0x00, 2, 1, 0, 3, 0x53), // FADD.S f3,f1,f2
        encode_r_raw(0x00, 2, 2, 0, 1, 0x53), // overwrite f1 after the older read
        encode_r_raw(0x00, 1, 3, 0, 4, 0x53), // FADD.S f4,f3,f1
        encode_r_raw(0x50, 1, 3, 2, 7, 0x53), // FEQ.S x7,f3,f1
        encode_r_raw(0x11, 6, 5, 0, 8, 0x53), // FSGNJ.D f8,f5,f6
        encode_r_raw(0x09, 7, 5, 0, 9, 0x53), // FMUL.D f9,f5,f7
        encode_r_raw(0x14, 2, 1, 0, 10, 0x53), // FMIN.S f10,f1,f2
        0x00100073U
    };
    OoOCore fp_arithmetic(OoOCore::decode_rv64(fp_arithmetic_program));
    fp_arithmetic.write_fp_register(1, FPU::box_single(0x3FC00000U)); // 1.5
    fp_arithmetic.write_fp_register(2, FPU::box_single(0x3FC00000U));
    fp_arithmetic.write_fp_register(5, 0x3FF8000000000000ULL); // 1.5
    fp_arithmetic.write_fp_register(6, 0xC000000000000000ULL); // -2.0
    fp_arithmetic.write_fp_register(7, 0x4000000000000000ULL); // 2.0
    fp_arithmetic.run(500);
    CHECK(fp_arithmetic.read_fp_register(3) == FPU::box_single(0x40400000U)); // 3.0
    CHECK(fp_arithmetic.read_fp_register(1) == FPU::box_single(0x40400000U));
    CHECK(fp_arithmetic.read_fp_register(4) == FPU::box_single(0x40C00000U)); // 6.0
    CHECK(fp_arithmetic.read_register(7) == 1);
    CHECK(fp_arithmetic.read_fp_register(8) == 0xBFF8000000000000ULL); // -1.5
    CHECK(fp_arithmetic.read_fp_register(9) == 0x4008000000000000ULL); // 3.0
    CHECK(fp_arithmetic.read_fp_register(10) == FPU::box_single(0x3FC00000U)); // 1.5

    const std::vector<rvlabs::u32> decoded_m_program{
        encode_i_raw(-9, 0, 0, 1),
        encode_i_raw(4, 0, 0, 2),
        encode_r_raw(1, 2, 1, 1, 3),              // MULH
        encode_r_raw(1, 2, 1, 2, 4),              // MULHSU
        encode_r_raw(1, 2, 1, 3, 5),              // MULHU
        encode_r_raw(1, 2, 1, 6, 6),              // REM
        encode_r_raw(1, 2, 1, 7, 7),              // REMU
        encode_r_raw(1, 2, 1, 4, 8, 0x3B),        // DIVW
        encode_r_raw(1, 2, 1, 6, 9, 0x3B),        // REMW
        encode_r_raw(1, 2, 1, 5, 10, 0x3B),       // DIVUW
        encode_r_raw(1, 2, 1, 7, 11, 0x3B),       // REMUW
        encode_r_raw(1, 2, 1, 0, 12, 0x3B),       // MULW
        encode_i_opcode(5, 1, 0, 13, 0x1B),       // ADDIW
        encode_i_opcode(0x401, 1, 5, 14, 0x1B),   // SRAIW
        encode_i_opcode(3, 2, 1, 15, 0x1B),       // SLLIW
        encode_i_opcode(0x001, 1, 5, 16, 0x1B),   // SRLIW
        encode_r_raw(0, 2, 1, 0, 17, 0x3B),       // ADDW
        0x00100073U
    };
    OoOCore decoded_m_core(OoOCore::decode_rv64(decoded_m_program));
    decoded_m_core.run(500);
    CHECK(decoded_m_core.halted());
    CHECK(decoded_m_core.read_register(3) == ~rvlabs::u64{0});
    CHECK(decoded_m_core.read_register(4) == ~rvlabs::u64{0});
    CHECK(decoded_m_core.read_register(5) == 3);
    CHECK(decoded_m_core.read_register(6) == static_cast<rvlabs::u64>(-1));
    CHECK(decoded_m_core.read_register(7) == 3);
    CHECK(decoded_m_core.read_register(8) == static_cast<rvlabs::u64>(-2));
    CHECK(decoded_m_core.read_register(9) == static_cast<rvlabs::u64>(-1));
    CHECK(decoded_m_core.read_register(10) == 1073741821U);
    CHECK(decoded_m_core.read_register(11) == 3);
    CHECK(decoded_m_core.read_register(12) == static_cast<rvlabs::u64>(-36));
    CHECK(decoded_m_core.read_register(13) == static_cast<rvlabs::u64>(-4));
    CHECK(decoded_m_core.read_register(14) == static_cast<rvlabs::u64>(-5));
    CHECK(decoded_m_core.read_register(15) == 32);
    CHECK(decoded_m_core.read_register(16) == 0x7FFFFFFBU);
    CHECK(decoded_m_core.read_register(17) == static_cast<rvlabs::u64>(-5));

    const auto encode_csr_raw = [](int csr, int rs1_or_zimm, int funct3, int rd) {
        return (static_cast<rvlabs::u32>(csr) << 20U) |
            (static_cast<rvlabs::u32>(rs1_or_zimm) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (static_cast<rvlabs::u32>(rd) << 7U) | 0x73U;
    };
    // CSR read/modify/write forms execute at ROB retirement and preserve
    // the old CSR value for the destination register.
    const std::vector<rvlabs::u32> csr_program{
        encode_i_raw(0x55, 0, 0, 1),
        encode_csr_raw(0x340, 1, 1, 2), // CSRRW x2,mscratch,x1
        encode_csr_raw(0x340, 1, 2, 3), // CSRRS x3,mscratch,x1
        encode_csr_raw(0x340, 1, 3, 4), // CSRRC x4,mscratch,x1
        encode_csr_raw(0x340, 7, 5, 5), // CSRRWI x5,mscratch,7
        encode_csr_raw(0x340, 8, 6, 6), // CSRRSI x6,mscratch,8
        encode_csr_raw(0x340, 1, 7, 7), // CSRRCI x7,mscratch,1
        encode_csr_raw(0x340, 0, 2, 8), // CSRRS x8,mscratch,x0 (read only)
        0x00100073U
    };
    OoOCore csr_core(OoOCore::decode_rv64(csr_program));
    csr_core.run(300);
    CHECK(csr_core.read_register(2) == 0);
    CHECK(csr_core.read_register(3) == 0x55);
    CHECK(csr_core.read_register(4) == 0x55);
    CHECK(csr_core.read_register(5) == 0);
    CHECK(csr_core.read_register(6) == 7);
    CHECK(csr_core.read_register(7) == 15);
    CHECK(csr_core.read_register(8) == 14);
    CHECK(csr_core.csrs().read(CSRFile::MSCRATCH) == 14);

    // ECALL precisely squashes the speculative fall-through, enters the
    // machine trap vector, and MRET resumes from the handler-written mepc.
    const std::vector<rvlabs::u32> trap_handler_program{
        encode_i_raw(1, 0, 0, 10),
        0x00000073U,                              // ECALL at byte PC 4
        encode_i_raw(99, 0, 0, 11),               // squashed and skipped by mepc
        encode_i_raw(88, 0, 0, 12),               // squashed and skipped by mepc
        encode_i_raw(32, 0, 0, 2),                // handler: resume at byte PC 32
        encode_csr_raw(0x341, 2, 1, 0),            // CSRRW x0,mepc,x2
        encode_i_raw(42, 0, 0, 3),
        0x30200073U,                              // MRET
        encode_i_raw(7, 0, 0, 4),
        0x00100073U
    };
    OoOCore trap_core(OoOCore::decode_rv64(trap_handler_program));
    trap_core.csrs().write(CSRFile::MTVEC, 16);
    trap_core.run(500);
    CHECK(trap_core.halted());
    CHECK(trap_core.read_register(10) == 1);
    CHECK(trap_core.read_register(11) == 0);
    CHECK(trap_core.read_register(12) == 0);
    CHECK(trap_core.read_register(3) == 42);
    CHECK(trap_core.read_register(4) == 7);
    CHECK(trap_core.csrs().read(CSRFile::MCAUSE) == 11);
    CHECK(trap_core.csrs().read(CSRFile::MEPC) == 32);
    CHECK(trap_core.csrs().last_trap().valid);
    CHECK(trap_core.csrs().last_trap().pc == 4);
    CHECK(trap_core.statistics().squashed_instructions >= 2);

    // A user-mode ECALL records cause 8 and MRET restores the saved U mode.
    const std::vector<rvlabs::u32> user_ecall_program{
        0x00000073U,
        encode_i_raw(16, 0, 0, 2),
        encode_csr_raw(0x341, 2, 1, 0),
        0x30200073U,
        0x00100073U
    };
    OoOCore user_ecall(OoOCore::decode_rv64(user_ecall_program));
    user_ecall.csrs().write(CSRFile::MTVEC, 4);
    user_ecall.csrs().set_privilege(PrivilegeLevel::User);
    user_ecall.run(300);
    CHECK(user_ecall.csrs().last_trap().cause == 8);
    CHECK(user_ecall.csrs().privilege() == PrivilegeLevel::User);

    // FENCE.I is a serializing no-op because this model has no I-cache.
    OoOCore fence_i_core(OoOCore::decode_rv64({
        encode_i_raw(1, 0, 0, 1), 0x0000100FU,
        encode_i_raw(2, 0, 0, 2), 0x00100073U
    }));
    fence_i_core.run(100);
    CHECK(fence_i_core.read_register(1) == 1);
    CHECK(fence_i_core.read_register(2) == 2);

    // Machine external interrupts are sampled at retirement boundaries.
    // The older instruction completes first; the pending interrupt then
    // redirects to mtvec without allowing younger fall-through to retire.
    const std::vector<rvlabs::u32> interrupt_program{
        encode_i_raw(1, 0, 0, 1),
        encode_i_raw(99, 0, 0, 3),
        0x00100073U,
        0x00100073U,
        encode_i_raw(9, 0, 0, 2),
        0x00100073U
    };
    OoOCore interrupt_core(OoOCore::decode_rv64(interrupt_program));
    interrupt_core.csrs().write(CSRFile::MTVEC, 16);
    interrupt_core.csrs().write(CSRFile::MSTATUS, 1U << 3U);
    interrupt_core.csrs().write(CSRFile::MIE, (1U << 11U) | (1U << 3U));
    interrupt_core.tick();
    interrupt_core.csrs().write(CSRFile::MIP, (1U << 11U) | (1U << 3U));
    interrupt_core.run(200);
    CHECK(interrupt_core.read_register(1) == 1);
    CHECK(interrupt_core.read_register(2) == 9);
    CHECK(interrupt_core.read_register(3) == 0);
    CHECK(interrupt_core.csrs().read(CSRFile::MCAUSE) == ((1ULL << 63U) | 11U));
    CHECK(interrupt_core.csrs().last_trap().valid);
    CHECK(interrupt_core.csrs().last_trap().interrupt);
    CHECK(interrupt_core.last_trap().interrupt);
    CHECK(interrupt_core.last_trap().cause_code == 11);

    // Global machine interrupt disable prevents delivery while executing in M mode.
    OoOCore masked_interrupt(OoOCore::decode_rv64({
        encode_i_raw(5, 0, 0, 1), 0x00100073U
    }));
    masked_interrupt.csrs().write(CSRFile::MTVEC, 0);
    masked_interrupt.csrs().write(CSRFile::MIE, 1U << 11U);
    masked_interrupt.csrs().write(CSRFile::MIP, 1U << 11U);
    masked_interrupt.run(100);
    CHECK(masked_interrupt.read_register(1) == 5);
    CHECK(!masked_interrupt.last_trap().interrupt);

    // Counter CSRs observe all older instructions retired earlier in the same cycle.
    OoOCore counter_core(OoOCore::decode_rv64({
        encode_i_raw(1, 0, 0, 1),
        encode_csr_raw(0xC00, 0, 2, 2), // CSRRS x2,cycle,x0
        encode_csr_raw(0xC02, 0, 2, 3), // CSRRS x3,instret,x0
        0x00100073U
    }));
    counter_core.run(100);
    CHECK(counter_core.read_register(2) > 0);
    CHECK(counter_core.read_register(3) == 2);

    // A direct jump outside the loaded image raises an instruction access fault
    // at the jump, rather than failing during static decode.
    OoOCore direct_fetch_fault(OoOCore::decode_rv64({encode_j_raw(0x1000, 0), 0x00100073U}));
    direct_fetch_fault.csrs().write(CSRFile::MTVEC, 0x2000);
    direct_fetch_fault.run(100);
    CHECK(direct_fetch_fault.csrs().read(CSRFile::MCAUSE) == 1);
    CHECK(direct_fetch_fault.csrs().read(CSRFile::MEPC) == 0x1000);
    CHECK(direct_fetch_fault.csrs().read(CSRFile::MTVAL) == 0x1000);
    CHECK(direct_fetch_fault.last_trap().pc == 0x1000);

    // With IALIGN=32, a taken direct jump to a halfword boundary traps precisely.
    OoOCore direct_alignment_fault(OoOCore::decode_rv64({encode_j_raw(2, 0), 0x00100073U}));
    direct_alignment_fault.csrs().write(CSRFile::MTVEC, 0x2000);
    direct_alignment_fault.run(100);
    CHECK(direct_alignment_fault.csrs().read(CSRFile::MCAUSE) == 0);
    CHECK(direct_alignment_fault.csrs().read(CSRFile::MTVAL) == 2);

    // Mixed 16/32-bit RV64C decoding tracks byte PCs, instruction lengths,
    // compressed arithmetic, branch destinations, and PC+2 JALR links.
    const std::vector<rvlabs::u8> compressed_arithmetic_image{
        0x85, 0x00, // C.ADDI x1,1
        0x85, 0x00, // C.ADDI x1,1
        0x02, 0x90  // C.EBREAK
    };
    OoOCore compressed_arithmetic(OoOCore::decode_rv64c(compressed_arithmetic_image));
    compressed_arithmetic.run(100);
    CHECK(compressed_arithmetic.halted());
    CHECK(compressed_arithmetic.read_register(1) == 2);

    const std::vector<rvlabs::u8> mixed_width_image{
        0x01, 0x00,                         // C.NOP at PC 0
        0x93, 0x01, 0x70, 0x00,             // ADDI x3,x0,7 at PC 2
        0x02, 0x90                          // C.EBREAK at PC 6
    };
    OoOCore mixed_width(OoOCore::decode_rv64c(mixed_width_image));
    mixed_width.run(100);
    CHECK(mixed_width.read_register(3) == 7);
    CHECK(mixed_width.pc() == 6);

    const std::vector<rvlabs::u8> compressed_branch_image{
        0x11, 0xC0, // C.BEQZ x8,+4: branch from PC 0 to PC 4
        0xA5, 0x44, // wrong path: C.LI x9,9
        0x29, 0x45, // target: C.LI x10,10
        0x02, 0x90  // C.EBREAK
    };
    OoOCore compressed_branch(OoOCore::decode_rv64c(compressed_branch_image));
    compressed_branch.run(100);
    CHECK(compressed_branch.read_register(9) == 0);
    CHECK(compressed_branch.read_register(10) == 10);
    CHECK(compressed_branch.statistics().branch_mispredictions == 1);

    const std::vector<rvlabs::u8> compressed_jalr_image{
        0x93, 0x02, 0x80, 0x00, // ADDI x5,x0,8 at PC 0
        0x82, 0x92,             // C.JALR x5 at PC 4; link is PC+2=6
        0x25, 0x44,             // wrong path: C.LI x8,9
        0xA5, 0x44,             // target PC 8: C.LI x9,9
        0x02, 0x90              // C.EBREAK
    };
    OoOCore compressed_jalr(OoOCore::decode_rv64c(compressed_jalr_image));
    compressed_jalr.run(100);
    CHECK(compressed_jalr.read_register(1) == 6);
    CHECK(compressed_jalr.read_register(8) == 0);
    CHECK(compressed_jalr.read_register(9) == 9);

    // Compressed LD/SD use the ordinary integer LSQ and preserve 64-bit data.
    rvlabs::memory::Memory compressed_memory(1024);
    compressed_memory.write64(256, 0x1122334455667788ULL);
    const rvlabs::u32 compressed_base = encode_i_raw(256, 0, 0, 8);
    const std::vector<rvlabs::u8> compressed_memory_image{
        static_cast<rvlabs::u8>(compressed_base), static_cast<rvlabs::u8>(compressed_base >> 8U),
        static_cast<rvlabs::u8>(compressed_base >> 16U), static_cast<rvlabs::u8>(compressed_base >> 24U),
        0x04, 0x60, // C.LD x9,0(x8)
        0x04, 0xE4, // C.SD x9,8(x8)
        0x02, 0x90  // C.EBREAK
    };
    OoOCore compressed_memory_core(OoOCore::decode_rv64c(compressed_memory_image), compressed_memory);
    compressed_memory_core.run(200);
    CHECK(compressed_memory_core.read_register(9) == 0x1122334455667788ULL);
    CHECK(compressed_memory.read64(264) == 0x1122334455667788ULL);

    // Longer-than-32-bit instruction prefixes become illegal instructions,
    // while the frontend still advances over their encoded length.
    const auto long_encoding = OoOCore::decode_rv64c({
        0x1F, 0x00, 0xAA, 0xBB, 0xCC, 0xDD, 0x02, 0x90
    });
    CHECK(long_encoding.size() == 2);
    CHECK(long_encoding[0].instruction_length == 6);
    CHECK(long_encoding[1].pc == 6);
    OoOCore long_encoding_core(long_encoding);
    long_encoding_core.csrs().write(CSRFile::MTVEC, 0x1000);
    long_encoding_core.run(100);
    CHECK(long_encoding_core.csrs().read(CSRFile::MCAUSE) == 2);
    CHECK(long_encoding_core.csrs().read(CSRFile::MTVAL) == 0xBBAA001FU);

    // Illegal-instruction mtval uses the raw encoding at a compressed PC,
    // not a fixed PC/4 array index.
    OoOCore compressed_illegal(OoOCore::decode_rv64c({
        0x01, 0x00, 0x00, 0x00, 0x02, 0x90 // C.NOP, reserved 0x0000, C.EBREAK
    }));
    compressed_illegal.csrs().write(CSRFile::MTVEC, 0x1000);
    compressed_illegal.run(100);
    CHECK(compressed_illegal.csrs().read(CSRFile::MEPC) == 2);
    CHECK(compressed_illegal.csrs().read(CSRFile::MTVAL) == 0);

    const rvlabs::u32 invalid_csr_raw = encode_csr_raw(0x7FF, 0, 1, 1);
    OoOCore compressed_csr_fault(OoOCore::decode_rv64c({
        0x01, 0x00,
        static_cast<rvlabs::u8>(invalid_csr_raw), static_cast<rvlabs::u8>(invalid_csr_raw >> 8U),
        static_cast<rvlabs::u8>(invalid_csr_raw >> 16U), static_cast<rvlabs::u8>(invalid_csr_raw >> 24U),
        0x02, 0x90
    }));
    compressed_csr_fault.csrs().write(CSRFile::MTVEC, 0x1000);
    compressed_csr_fault.run(100);
    CHECK(compressed_csr_fault.csrs().read(CSRFile::MEPC) == 2);
    CHECK(compressed_csr_fault.csrs().read(CSRFile::MTVAL) == invalid_csr_raw);

    // Unsupported encodings become precise illegal-instruction traps.
    OoOCore illegal_core(OoOCore::decode_rv64({0xFFFFFFFFU}));
    illegal_core.csrs().write(CSRFile::MTVEC, 0x1000);
    illegal_core.run(100);
    CHECK(illegal_core.halted());
    CHECK(illegal_core.csrs().read(CSRFile::MCAUSE) == 2);
    CHECK(illegal_core.csrs().read(CSRFile::MEPC) == 0);
    CHECK(illegal_core.csrs().read(CSRFile::MTVAL) == 0xFFFFFFFFU);

    const auto encode_u_raw = [](int immediate, int rd, int opcode) {
        return (static_cast<rvlabs::u32>(immediate) & 0xFFFFFU) << 12U |
            (static_cast<rvlabs::u32>(rd) << 7U) | static_cast<rvlabs::u32>(opcode);
    };
    const std::vector<rvlabs::u32> upper_immediate_program{
        encode_u_raw(0x12345, 1, 0x37), // LUI x1, 0x12345
        encode_u_raw(0x10, 2, 0x17),    // AUIPC x2, 0x10 (PC=4)
        0x00100073U
    };
    OoOCore upper_immediate_core(OoOCore::decode_rv64(upper_immediate_program));
    upper_immediate_core.run(100);
    CHECK(upper_immediate_core.read_register(1) == 0x12345000U);
    CHECK(upper_immediate_core.read_register(2) == 0x10004U);

    // Decoded JAL preserves its link-register rename while squashing younger work.
    const std::vector<rvlabs::u32> jal_program{
        encode_j_raw(8, 1),                       // JAL x1, +8
        encode_i_raw(99, 0, 0, 2),               // wrong path
        encode_i_raw(7, 0, 0, 3),
        0x00100073U
    };
    OoOCore jal_core(OoOCore::decode_rv64(jal_program));
    jal_core.run(200);
    CHECK(jal_core.halted());
    CHECK(jal_core.read_register(1) == 4);
    CHECK(jal_core.read_register(2) == 0);
    CHECK(jal_core.read_register(3) == 7);
    CHECK(jal_core.statistics().branch_mispredictions == 1);

    // Decoded JALR waits for its base register, redirects, and writes PC+4.
    const std::vector<rvlabs::u32> jalr_program{
        encode_i_raw(17, 0, 0, 5),               // JALR clears target bit 0, yielding byte address 16
        encode_jalr_raw(0, 5, 1),                // JALR x1, 0(x5)
        encode_i_raw(99, 0, 0, 2),               // wrong path
        encode_i_raw(88, 0, 0, 3),               // wrong path
        encode_i_raw(7, 0, 0, 4),
        0x00100073U
    };
    OoOCore jalr_core(OoOCore::decode_rv64(jalr_program));
    jalr_core.run(300);
    CHECK(jalr_core.halted());
    CHECK(jalr_core.read_register(1) == 8);
    CHECK(jalr_core.read_register(2) == 0);
    CHECK(jalr_core.read_register(3) == 0);
    CHECK(jalr_core.read_register(4) == 7);
    CHECK(jalr_core.statistics().branch_mispredictions == 1);

    // If multiple branches resolve together, the oldest redirect wins.
    OoOCore competing_branches({
        {OoOpcode::AddImmediate, 1, 0, 0, 1},
        {OoOpcode::AddImmediate, 2, 0, 0, 1},
        {OoOpcode::BranchNotEqual, 0, 1, 0, 6},
        {OoOpcode::BranchNotEqual, 0, 2, 0, 8}, // younger redirect must be discarded
        {OoOpcode::AddImmediate, 3, 0, 0, 40},
        {OoOpcode::AddImmediate, 3, 0, 0, 50},
        {OoOpcode::AddImmediate, 3, 0, 0, 60},
        {OoOpcode::Halt, 0, 0, 0, 0},
        {OoOpcode::AddImmediate, 3, 0, 0, 80},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    competing_branches.run(200);
    CHECK(competing_branches.read_register(3) == 60);
    CHECK(competing_branches.statistics().branch_mispredictions == 1);

    // Same architectural destination is renamed independently (WAW).
    OoOCore waw({
        {OoOpcode::AddImmediate, 1, 0, 0, 7},
        {OoOpcode::AddImmediate, 1, 0, 0, 19},
        {OoOpcode::AddImmediate, 2, 1, 0, 1},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    waw.run(100);
    CHECK(waw.read_register(1) == 19);
    CHECK(waw.read_register(2) == 20);

    OoOCore signed_div({
        {OoOpcode::AddImmediate, 1, 0, 0, -21},
        {OoOpcode::AddImmediate, 2, 0, 0, 4},
        {OoOpcode::Div, 3, 1, 2, 0},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    signed_div.run(100);
    CHECK(signed_div.read_register(3) == static_cast<rvlabs::u64>(-5));

    // OoO load/store queue: stores become visible only at retirement, and
    // a younger same-address load may forward from the youngest older store.
    rvlabs::memory::Memory lsq_memory(1024);
    std::vector<OoInstruction> lsq_program{
        {OoOpcode::AddImmediate, 1, 0, 0, 256},
        {OoOpcode::AddImmediate, 2, 0, 0, 42},
        {OoOpcode::Store, 0, 1, 2, 0, 4},
        {OoOpcode::Load, 3, 1, 0, 0, 4, true},
        {OoOpcode::Halt, 0, 0, 0, 0}
    };
    OoOCore lsq_core(std::move(lsq_program), lsq_memory);
    lsq_core.run(200);
    CHECK(lsq_core.halted());
    CHECK(lsq_core.read_register(3) == 42);
    CHECK(lsq_memory.read32(256) == 42);
    CHECK(lsq_core.statistics().load_forwardings == 1);
    CHECK(lsq_core.statistics().memory_operations_retired == 2);
    CHECK(lsq_core.statistics().store_queue_entries == 1);

    // Partial-overlap loads forward only the overlapping bytes from an
    // older store without waiting for that store to retire.
    rvlabs::memory::Memory overlap_memory(1024);
    OoOCore overlap_core({
        {OoOpcode::AddImmediate, 1, 0, 0, 300},
        {OoOpcode::AddImmediate, 2, 0, 0, 0x11223344},
        {OoOpcode::Store, 0, 1, 2, 0, 4},
        {OoOpcode::Load, 3, 1, 0, 1, 1, true},
        {OoOpcode::Halt, 0, 0, 0, 0}
    }, overlap_memory);
    overlap_core.run(200);
    CHECK(overlap_core.read_register(3) == 0x33);
    CHECK(overlap_memory.read32(300) == 0x11223344);
    CHECK(overlap_core.statistics().load_forwardings == 1);

    // Overlapping stores are applied oldest-to-youngest per byte, so the
    // latest older store supplies the final value of each byte it touches.
    rvlabs::memory::Memory layered_memory(1024);
    OoOCore layered_forwarding({
        {OoOpcode::AddImmediate, 1, 0, 0, 400},
        {OoOpcode::AddImmediate, 2, 0, 0, 0x11223344},
        {OoOpcode::AddImmediate, 3, 0, 0, 0xAA},
        {OoOpcode::Store, 0, 1, 2, 0, 4},
        {OoOpcode::Store, 0, 1, 3, 1, 1},
        {OoOpcode::Load, 4, 1, 0, 0, 4, true},
        {OoOpcode::Halt, 0, 0, 0, 0}
    }, layered_memory);
    layered_forwarding.run(200);
    CHECK(layered_forwarding.read_register(4) == 0x1122AA44);
    CHECK(layered_memory.read32(400) == 0x1122AA44);
    CHECK(layered_forwarding.statistics().load_forwardings == 1);

    // The actual RV64 decoder feeds loads/stores into the OoO LSQ.
    const auto encode_s_raw = [](int immediate, int rs2, int rs1, int funct3) {
        const rvlabs::u32 value = static_cast<rvlabs::u32>(immediate);
        return ((value >> 5U) & 0x7FU) << 25U |
            (static_cast<rvlabs::u32>(rs2) << 20U) |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (value & 0x1FU) << 7U | 0x23U;
    };
    const auto encode_load_raw = [](int immediate, int rs1, int funct3, int rd) {
        return (static_cast<rvlabs::u32>(immediate) & 0xFFFU) << 20U |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (static_cast<rvlabs::u32>(rd) << 7U) | 0x03U;
    };
    const auto encode_fp_load = [](int immediate, int rs1, int funct3, int rd) {
        return (static_cast<rvlabs::u32>(immediate) & 0xFFFU) << 20U |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (static_cast<rvlabs::u32>(rd) << 7U) | 0x07U;
    };
    const auto encode_fp_store = [](int immediate, int rs2, int rs1, int funct3) {
        const rvlabs::u32 value = static_cast<rvlabs::u32>(immediate);
        return ((value >> 5U) & 0x7FU) << 25U |
            (static_cast<rvlabs::u32>(rs2) << 20U) |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (value & 0x1FU) << 7U | 0x27U;
    };
    rvlabs::memory::Memory fp_memory(1024);
    fp_memory.write32(256, 0x3FC00000U);
    fp_memory.write64(264, 0x4000000000000000ULL);
    const std::vector<rvlabs::u32> fp_memory_program{
        encode_i_raw(256, 0, 0, 8),
        encode_fp_load(0, 8, 2, 1),   // FLW f1,0(x8)
        encode_fp_store(4, 1, 8, 2),  // FSW f1,4(x8)
        encode_fp_load(8, 8, 3, 2),   // FLD f2,8(x8)
        encode_fp_store(16, 2, 8, 3), // FSD f2,16(x8)
        0x00100073U
    };
    OoOCore fp_memory_core(OoOCore::decode_rv64(fp_memory_program), fp_memory);
    fp_memory_core.run(300);
    CHECK(fp_memory_core.read_fp_register(1) == FPU::box_single(0x3FC00000U));
    CHECK(fp_memory_core.read_fp_register(2) == 0x4000000000000000ULL);
    CHECK(fp_memory.read32(260) == 0x3FC00000U);
    CHECK(fp_memory.read64(272) == 0x4000000000000000ULL);

    const std::vector<rvlabs::u32> decoded_memory_program{
        encode_i_raw(320, 0, 0, 1),
        encode_i_raw(55, 0, 0, 2),
        encode_s_raw(0, 2, 1, 2),
        encode_load_raw(0, 1, 2, 3),
        0x00100073U
    };
    rvlabs::memory::Memory decoded_memory(1024);
    OoOCore decoded_memory_core(OoOCore::decode_rv64(decoded_memory_program), decoded_memory);
    decoded_memory_core.run(200);
    CHECK(decoded_memory_core.read_register(3) == 55);
    CHECK(decoded_memory.read32(320) == 55);
    CHECK(decoded_memory_core.statistics().load_forwardings == 1);

    // Speculative stores on a mispredicted path never become architecturally visible.
    rvlabs::memory::Memory squash_memory(1024);
    OoOCore squash_store({
        {OoOpcode::AddImmediate, 1, 0, 0, 400},
        {OoOpcode::AddImmediate, 2, 0, 0, 99},
        {OoOpcode::BranchEqual, 0, 0, 0, 4},
        {OoOpcode::Store, 0, 1, 2, 0, 4},
        {OoOpcode::Halt, 0, 0, 0, 0}
    }, squash_memory);
    squash_store.run(200);
    CHECK(squash_memory.read32(400) == 0);
    CHECK(squash_store.statistics().squashed_instructions >= 1);

    // A fence cannot issue until older memory operations have retired.
    rvlabs::memory::Memory fence_memory(1024);
    std::vector<OoInstruction> fence_program{
        {OoOpcode::AddImmediate, 1, 0, 0, 128},
        {OoOpcode::AddImmediate, 2, 0, 0, 77},
        {OoOpcode::Store, 0, 1, 2, 0, 4},
        {OoOpcode::Fence, 0, 0, 0, 0},
        {OoOpcode::Load, 3, 1, 0, 0, 4, true},
        {OoOpcode::Halt, 0, 0, 0, 0}
    };
    OoOCore fence_core(std::move(fence_program), fence_memory);
    fence_core.run(200);
    CHECK(fence_core.read_register(3) == 77);
    CHECK(fence_core.statistics().memory_operations_retired == 2);

    // Precise OoO traps are reported only when the faulting instruction
    // reaches the ROB head. Older writes retire; younger writes are squashed.
    rvlabs::memory::Memory trap_memory(1024);
    OoOCore misaligned_load({
        {OoOpcode::AddImmediate, 1, 0, 0, 301},
        {OoOpcode::Load, 2, 1, 0, 0, 4, true},
        {OoOpcode::AddImmediate, 3, 0, 0, 77},
        {OoOpcode::Halt, 0, 0, 0, 0}
    }, trap_memory);
    misaligned_load.csrs().write(CSRFile::MTVEC, 0x1000);
    misaligned_load.run(200);
    CHECK(misaligned_load.halted());
    CHECK(misaligned_load.last_trap().valid);
    CHECK(misaligned_load.last_trap().cause == OoOTrapCause::LoadAddressMisaligned);
    CHECK(misaligned_load.last_trap().pc == 4);
    CHECK(misaligned_load.last_trap().value == 301);
    CHECK(misaligned_load.read_register(1) == 301);
    CHECK(misaligned_load.read_register(3) == 0);

    OoOCore out_of_bounds_load({
        {OoOpcode::AddImmediate, 1, 0, 0, 1024},
        {OoOpcode::Load, 2, 1, 0, 0, 4, true},
        {OoOpcode::AddImmediate, 3, 0, 0, 77},
        {OoOpcode::Halt, 0, 0, 0, 0}
    }, trap_memory);
    out_of_bounds_load.csrs().write(CSRFile::MTVEC, 0x1000);
    out_of_bounds_load.run(200);
    CHECK(out_of_bounds_load.last_trap().valid);
    CHECK(out_of_bounds_load.last_trap().cause == OoOTrapCause::LoadAccessFault);
    CHECK(out_of_bounds_load.last_trap().pc == 4);
    CHECK(out_of_bounds_load.last_trap().value == 1024);
    CHECK(out_of_bounds_load.read_register(3) == 0);

    OoOCore out_of_bounds_store({
        {OoOpcode::AddImmediate, 1, 0, 0, 1024},
        {OoOpcode::AddImmediate, 2, 0, 0, 55},
        {OoOpcode::Store, 0, 1, 2, 0, 4},
        {OoOpcode::AddImmediate, 3, 0, 0, 77},
        {OoOpcode::Halt, 0, 0, 0, 0}
    }, trap_memory);
    out_of_bounds_store.csrs().write(CSRFile::MTVEC, 0x1000);
    out_of_bounds_store.run(200);
    CHECK(out_of_bounds_store.last_trap().valid);
    CHECK(out_of_bounds_store.last_trap().cause == OoOTrapCause::StoreAccessFault);
    CHECK(out_of_bounds_store.last_trap().pc == 8);
    CHECK(out_of_bounds_store.last_trap().value == 1024);
    CHECK(out_of_bounds_store.read_register(3) == 0);

    OoOCore misaligned_jalr({
        {OoOpcode::AddImmediate, 5, 0, 0, 2},
        {OoOpcode::JumpRegisterAndLink, 1, 5, 0, 0, 0, false, 8},
        {OoOpcode::AddImmediate, 2, 0, 0, 77},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    misaligned_jalr.csrs().write(CSRFile::MTVEC, 0x1000);
    misaligned_jalr.run(200);
    CHECK(misaligned_jalr.last_trap().valid);
    CHECK(misaligned_jalr.last_trap().cause == OoOTrapCause::InstructionAddressMisaligned);
    CHECK(misaligned_jalr.last_trap().pc == 4);
    CHECK(misaligned_jalr.last_trap().value == 2);
    CHECK(misaligned_jalr.read_register(1) == 0);
    CHECK(misaligned_jalr.read_register(2) == 0);

    // Expanded decoded integer ALU and signed/unsigned branch predicates.
    OoOCore integer_alu({
        {OoOpcode::AddImmediate, 1, 0, 0, -9},
        {OoOpcode::AddImmediate, 2, 0, 0, 4},
        {OoOpcode::SetLessThan, 3, 1, 2, 0},
        {OoOpcode::SetLessThanUnsigned, 4, 1, 2, 0},
        {OoOpcode::ShiftRightArithmeticImmediate, 5, 1, 0, 1},
        {OoOpcode::XorImmediate, 6, 2, 0, 3},
        {OoOpcode::BranchLessThan, 0, 1, 2, 8},
        {OoOpcode::AddImmediate, 7, 0, 0, 99},
        {OoOpcode::AddImmediate, 7, 0, 0, 11},
        {OoOpcode::Halt, 0, 0, 0, 0}
    });
    integer_alu.run(200);
    CHECK(integer_alu.read_register(3) == 1);
    CHECK(integer_alu.read_register(4) == 0);
    CHECK(integer_alu.read_register(5) == static_cast<rvlabs::u64>(-5));
    CHECK(integer_alu.read_register(6) == 7);
    CHECK(integer_alu.read_register(7) == 11);

    // Decoded RV64A operations use the coherent memory's serialized
    // reservation/conditional-store and AMO paths. Effects occur at ROB commit.
    const auto encode_atomic_raw = [](int funct5, int rs2, int rs1, int funct3, int rd) {
        return (static_cast<rvlabs::u32>(funct5) << 27U) |
            (static_cast<rvlabs::u32>(rs2) << 20U) |
            (static_cast<rvlabs::u32>(rs1) << 15U) |
            (static_cast<rvlabs::u32>(funct3) << 12U) |
            (static_cast<rvlabs::u32>(rd) << 7U) | 0x2FU;
    };
    rvlabs::memory::Memory atomic_memory(1024);
    atomic_memory.write64(256, 10);
    rvlabs::memory::CoherentMemory atomic_coherence(atomic_memory, 1);
    const std::vector<rvlabs::u32> atomic_program{
        encode_i_raw(256, 0, 0, 1),                  // address
        encode_i_raw(5, 0, 0, 2),                    // operand
        encode_atomic_raw(0b00000, 2, 1, 2, 3),      // AMOADD.W x3,x2,(x1)
        encode_atomic_raw(0b00010, 0, 1, 3, 4),      // LR.D x4,(x1)
        encode_i_raw(7, 0, 0, 5),                    // replacement
        encode_atomic_raw(0b00011, 5, 1, 3, 6),      // SC.D x6,x5,(x1)
        0x00100073U
    };
    OoOCore atomic_core(OoOCore::decode_rv64(atomic_program),
        atomic_memory, atomic_coherence, 0);
    atomic_core.run(300);
    atomic_coherence.flush();
    CHECK(atomic_core.halted());
    CHECK(atomic_core.read_register(3) == 10);
    CHECK(atomic_core.read_register(4) == 15);
    CHECK(atomic_core.read_register(6) == 0);
    CHECK(atomic_memory.read64(256) == 7);
    CHECK(atomic_coherence.statistics(0).atomic_operations == 3);

    // An atomic operation on a mispredicted path must never reach the
    // coherent-memory subsystem or change backing memory.
    rvlabs::memory::Memory squash_atomic_memory(1024);
    squash_atomic_memory.write32(256, 13);
    rvlabs::memory::CoherentMemory squash_atomic_coherence(squash_atomic_memory, 1);
    const std::vector<rvlabs::u32> squash_atomic_program{
        encode_i_raw(256, 0, 0, 1),
        encode_i_raw(99, 0, 0, 2),
        encode_b_raw(8, 0, 0, 0),                    // BEQ x0,x0,+8
        encode_atomic_raw(0b00000, 2, 1, 2, 3),      // wrong-path AMOADD.W
        0x00100073U
    };
    OoOCore squash_atomic_core(OoOCore::decode_rv64(squash_atomic_program),
        squash_atomic_memory, squash_atomic_coherence, 0);
    squash_atomic_core.run(200);
    squash_atomic_coherence.flush();
    CHECK(squash_atomic_memory.read32(256) == 13);
    CHECK(squash_atomic_coherence.statistics(0).atomic_operations == 0);

    // Exercise the remaining AMO operation selectors, including the
    // signed/unsigned min/max distinction for 64-bit values.
    const auto run_amo = [&](int funct5, int funct3, int old_value, int operand) {
        rvlabs::memory::Memory memory(1024);
        if (funct3 == 2) memory.write32(256, static_cast<rvlabs::u32>(old_value));
        else memory.write64(256, static_cast<rvlabs::u64>(static_cast<rvlabs::i64>(old_value)));
        rvlabs::memory::CoherentMemory coherent(memory, 1);
        const std::vector<rvlabs::u32> program{
            encode_i_raw(256, 0, 0, 1),
            encode_i_raw(operand, 0, 0, 2),
            encode_atomic_raw(funct5, 2, 1, funct3, 3),
            0x00100073U
        };
        OoOCore core(OoOCore::decode_rv64(program), memory, coherent, 0);
        core.run(200);
        coherent.flush();
        return std::pair<rvlabs::u64, rvlabs::u64>{
            core.read_register(3), funct3 == 2 ? memory.read32(256) : memory.read64(256)};
    };
    const auto amo_swap = run_amo(0b00001, 2, 18, 52);
    CHECK(amo_swap.first == 18 && amo_swap.second == 52);
    const auto amo_xor = run_amo(0b00100, 2, 18, 52);
    CHECK(amo_xor.first == 18 && amo_xor.second == (18U ^ 52U));
    const auto amo_or = run_amo(0b01000, 2, 18, 52);
    CHECK(amo_or.first == 18 && amo_or.second == (18U | 52U));
    const auto amo_and = run_amo(0b01100, 2, 18, 52);
    CHECK(amo_and.first == 18 && amo_and.second == (18U & 52U));
    const auto amo_min = run_amo(0b10000, 3, -5, 3);
    CHECK(amo_min.first == static_cast<rvlabs::u64>(-5));
    CHECK(amo_min.second == static_cast<rvlabs::u64>(-5));
    const auto amo_max = run_amo(0b10100, 3, -5, 3);
    CHECK(amo_max.first == static_cast<rvlabs::u64>(-5) && amo_max.second == 3);
    const auto amo_minu = run_amo(0b11000, 3, -1, 3);
    CHECK(amo_minu.first == static_cast<rvlabs::u64>(-1) && amo_minu.second == 3);
    const auto amo_maxu = run_amo(0b11100, 3, 3, -1);
    CHECK(amo_maxu.first == 3 && amo_maxu.second == static_cast<rvlabs::u64>(-1));

    // LR.W/SC.W use the 32-bit reservation width and return sign-extended
    // loaded data plus the architectural SC success code.
    rvlabs::memory::Memory atomic_word_memory(1024);
    atomic_word_memory.write32(256, 42);
    rvlabs::memory::CoherentMemory atomic_word_coherence(atomic_word_memory, 1);
    const std::vector<rvlabs::u32> atomic_word_program{
        encode_i_raw(256, 0, 0, 1),
        encode_atomic_raw(0b00010, 0, 1, 2, 3),      // LR.W x3,(x1)
        encode_i_raw(77, 0, 0, 2),
        encode_atomic_raw(0b00011, 2, 1, 2, 4),      // SC.W x4,x2,(x1)
        0x00100073U
    };
    OoOCore atomic_word_core(OoOCore::decode_rv64(atomic_word_program),
        atomic_word_memory, atomic_word_coherence, 0);
    atomic_word_core.run(200);
    atomic_word_coherence.flush();
    CHECK(atomic_word_core.read_register(3) == 42);
    CHECK(atomic_word_core.read_register(4) == 0);
    CHECK(atomic_word_memory.read32(256) == 77);

    bool rejected_configuration = false;
    try {
        OoOCore invalid({}, OoOConfig{32});
        (void)invalid;
    } catch (const rvlabs::Error&) {
        rejected_configuration = true;
    }
    CHECK(rejected_configuration);

    // Reset restores the initial rename map and architectural state.
    core.reset();
    CHECK(core.read_register(1) == 0);
    CHECK(core.statistics().cycles == 0);

    return failures == 0 ? 0 : 1;
}
