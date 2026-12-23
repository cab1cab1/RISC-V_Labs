#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/common/errors.hpp"
#include "rvlabs/cpu/alu.hpp"
#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/cpu/rv64c.hpp"
#include "rvlabs/memory/coherence.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace rvlabs::cpu {
namespace {
[[nodiscard]] u64 signed_word(u32 value) noexcept {
    return std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int32_t>(value)));
}
[[nodiscard]] u64 immediate_bits(i64 value) noexcept {
    return std::bit_cast<u64>(value);
}

[[nodiscard]] bool is_rvv_opcode(Opcode op) noexcept {
    switch (op) {
    case Opcode::Vsetvli: case Opcode::Vsetivli: case Opcode::Vsetvl:
    case Opcode::VaddVV: case Opcode::VsubVV: case Opcode::VmulVV:
    case Opcode::VdivuVV: case Opcode::VdivVV: case Opcode::VremuVV: case Opcode::VremVV:
    case Opcode::VandVV: case Opcode::VorVV: case Opcode::VxorVV:
    case Opcode::VaddVX: case Opcode::VsubVX: case Opcode::VmulVX:
    case Opcode::VdivuVX: case Opcode::VdivVX: case Opcode::VremuVX: case Opcode::VremVX:
    case Opcode::VandVX: case Opcode::VorVX: case Opcode::VxorVX:
    case Opcode::VaddVI: case Opcode::VrsubVI: case Opcode::VandVI:
    case Opcode::VorVI: case Opcode::VxorVI:
    case Opcode::VminuVV: case Opcode::VminVV: case Opcode::VmaxuVV: case Opcode::VmaxVV:
    case Opcode::VminuVX: case Opcode::VminVX: case Opcode::VmaxuVX: case Opcode::VmaxVX:
    case Opcode::VshiftLeftVV: case Opcode::VshiftRightVV: case Opcode::VshiftRightArithmeticVV:
    case Opcode::VshiftLeftVX: case Opcode::VshiftRightVX: case Opcode::VshiftRightArithmeticVX:
    case Opcode::VshiftLeftVI: case Opcode::VshiftRightVI: case Opcode::VshiftRightArithmeticVI:
    case Opcode::VcpopM: case Opcode::VfirstM:
    case Opcode::VrgatherVV: case Opcode::VrgatherVX: case Opcode::VrgatherVI:
    case Opcode::VslideUpVX: case Opcode::VslideDownVX: case Opcode::VslideUpVI: case Opcode::VslideDownVI:
    case Opcode::Vslide1UpVX: case Opcode::Vslide1DownVX: case Opcode::VcompressVM:
    case Opcode::VmsbfM: case Opcode::VmsofM: case Opcode::VmsifM:
    case Opcode::ViotaM: case Opcode::VidV:
    case Opcode::VmandnotMM: case Opcode::VmandMM: case Opcode::VmorMM: case Opcode::VmxorMM:
    case Opcode::VmornotMM: case Opcode::VmnandMM: case Opcode::VmnorMM: case Opcode::VmxnorMM:
    case Opcode::VredsumVS: case Opcode::VredandVS: case Opcode::VredorVS: case Opcode::VredxorVS:
    case Opcode::VredminuVS: case Opcode::VredminVS: case Opcode::VredmaxuVS: case Opcode::VredmaxVS:
    case Opcode::VmseqVV: case Opcode::VmsneVV: case Opcode::VmsltuVV: case Opcode::VmsltVV:
    case Opcode::VmsleuVV: case Opcode::VmsleVV: case Opcode::VmsgtuVV: case Opcode::VmsgtVV:
    case Opcode::VmseqVX: case Opcode::VmsneVX: case Opcode::VmsltuVX: case Opcode::VmsltVX:
    case Opcode::VmsleuVX: case Opcode::VmsleVX: case Opcode::VmsgtuVX: case Opcode::VmsgtVX:
    case Opcode::VmseqVI: case Opcode::VmsneVI: case Opcode::VmsleuVI: case Opcode::VmsleVI:
    case Opcode::VmsgtuVI: case Opcode::VmsgtVI:
                    case Opcode::VleMask: case Opcode::VseMask: case Opcode::VleWhole: case Opcode::VseWhole:
                    case Opcode::Vle8FF: case Opcode::Vle16FF: case Opcode::Vle32FF: case Opcode::Vle64FF:
            case Opcode::Vle8IndexedUnordered: case Opcode::Vle16IndexedUnordered:
            case Opcode::Vle32IndexedUnordered: case Opcode::Vle64IndexedUnordered:
            case Opcode::Vle8IndexedOrdered: case Opcode::Vle16IndexedOrdered:
            case Opcode::Vle32IndexedOrdered: case Opcode::Vle64IndexedOrdered:
            case Opcode::Vse8IndexedUnordered: case Opcode::Vse16IndexedUnordered:
            case Opcode::Vse32IndexedUnordered: case Opcode::Vse64IndexedUnordered:
            case Opcode::Vse8IndexedOrdered: case Opcode::Vse16IndexedOrdered:
            case Opcode::Vse32IndexedOrdered: case Opcode::Vse64IndexedOrdered:
    case Opcode::Vle8: case Opcode::Vle16: case Opcode::Vle32: case Opcode::Vle64:
    case Opcode::Vle8Strided: case Opcode::Vle16Strided:
    case Opcode::Vle32Strided: case Opcode::Vle64Strided:
    case Opcode::Vse8: case Opcode::Vse16: case Opcode::Vse32: case Opcode::Vse64:
    case Opcode::Vse8Strided: case Opcode::Vse16Strided:
    case Opcode::Vse32Strided: case Opcode::Vse64Strided:
        return true;
    default: return false;
    }
}

[[nodiscard]] bool is_pipeline_rvv_integer_opcode(Opcode op) noexcept {
    switch (op) {
    case Opcode::Vsetvli:
    case Opcode::Vsetvl:
    case Opcode::Vsetivli:
    case Opcode::VaddVV:
    case Opcode::VsubVV:
    case Opcode::VmulVV:
    case Opcode::VdivuVV:
    case Opcode::VdivVV:
    case Opcode::VremuVV:
    case Opcode::VremVV:
    case Opcode::VandVV:
    case Opcode::VorVV:
    case Opcode::VxorVV:
    case Opcode::VaddVX:
    case Opcode::VsubVX:
    case Opcode::VmulVX:
    case Opcode::VdivuVX:
    case Opcode::VdivVX:
    case Opcode::VremuVX:
    case Opcode::VremVX:
    case Opcode::VandVX:
    case Opcode::VorVX:
    case Opcode::VxorVX:
    case Opcode::VaddVI:
    case Opcode::VrsubVI:
    case Opcode::VandVI:
    case Opcode::VorVI:
    case Opcode::VxorVI:
    case Opcode::VminuVV:
    case Opcode::VminVV:
    case Opcode::VmaxuVV:
    case Opcode::VmaxVV:
    case Opcode::VminuVX:
    case Opcode::VminVX:
    case Opcode::VmaxuVX:
    case Opcode::VmaxVX:
    case Opcode::VshiftLeftVV:
    case Opcode::VshiftRightVV:
    case Opcode::VshiftRightArithmeticVV:
    case Opcode::VshiftLeftVX:
    case Opcode::VshiftRightVX:
    case Opcode::VshiftRightArithmeticVX:
    case Opcode::VshiftLeftVI:
    case Opcode::VshiftRightVI:
    case Opcode::VshiftRightArithmeticVI:
    case Opcode::VrgatherVV:
    case Opcode::VrgatherVX:
    case Opcode::VrgatherVI:
    case Opcode::VslideUpVX:
    case Opcode::VslideDownVX:
    case Opcode::VslideUpVI:
    case Opcode::VslideDownVI:
    case Opcode::Vslide1UpVX:
    case Opcode::Vslide1DownVX:
    case Opcode::VcompressVM:
    case Opcode::VmsbfM:
    case Opcode::VmsofM:
    case Opcode::VmsifM:
    case Opcode::ViotaM:
    case Opcode::VidV:
    case Opcode::VmandnotMM:
    case Opcode::VmandMM:
    case Opcode::VmorMM:
    case Opcode::VmxorMM:
    case Opcode::VmornotMM:
    case Opcode::VmnandMM:
    case Opcode::VmnorMM:
    case Opcode::VmxnorMM:
    case Opcode::VcpopM:
    case Opcode::VfirstM:
    case Opcode::VredsumVS:
    case Opcode::VredandVS:
    case Opcode::VredorVS:
    case Opcode::VredxorVS:
    case Opcode::VredminuVS:
    case Opcode::VredminVS:
    case Opcode::VredmaxuVS:
    case Opcode::VredmaxVS:
    case Opcode::VmseqVV:
    case Opcode::VmsneVV:
    case Opcode::VmsltuVV:
    case Opcode::VmsltVV:
    case Opcode::VmsleuVV:
    case Opcode::VmsleVV:
    case Opcode::VmsgtuVV:
    case Opcode::VmsgtVV:
    case Opcode::VmseqVX:
    case Opcode::VmsneVX:
    case Opcode::VmsltuVX:
    case Opcode::VmsltVX:
    case Opcode::VmsleuVX:
    case Opcode::VmsleVX:
    case Opcode::VmsgtuVX:
    case Opcode::VmsgtVX:
    case Opcode::VmseqVI:
    case Opcode::VmsneVI:
    case Opcode::VmsleuVI:
    case Opcode::VmsleVI:
    case Opcode::VmsgtuVI:
    case Opcode::VmsgtVI:
    case Opcode::Vle8:
    case Opcode::Vle16:
    case Opcode::Vle32:
    case Opcode::Vle64:
    case Opcode::Vle8Strided:
    case Opcode::Vle16Strided:
    case Opcode::Vle32Strided:
    case Opcode::Vle64Strided:
    case Opcode::Vse8:
    case Opcode::Vse16:
    case Opcode::Vse32:
    case Opcode::Vse64:
    case Opcode::Vse8Strided:
    case Opcode::Vse16Strided:
    case Opcode::Vse32Strided:
    case Opcode::Vse64Strided:
    case Opcode::Vle8IndexedUnordered:
    case Opcode::Vle16IndexedUnordered:
    case Opcode::Vle32IndexedUnordered:
    case Opcode::Vle64IndexedUnordered:
    case Opcode::Vle8IndexedOrdered:
    case Opcode::Vle16IndexedOrdered:
    case Opcode::Vle32IndexedOrdered:
    case Opcode::Vle64IndexedOrdered:
    case Opcode::Vse8IndexedUnordered:
    case Opcode::Vse16IndexedUnordered:
    case Opcode::Vse32IndexedUnordered:
    case Opcode::Vse64IndexedUnordered:
    case Opcode::Vse8IndexedOrdered:
    case Opcode::Vse16IndexedOrdered:
    case Opcode::Vse32IndexedOrdered:
    case Opcode::Vse64IndexedOrdered:
    case Opcode::VleMask:
    case Opcode::VseMask:
    case Opcode::VleWhole:
    case Opcode::VseWhole:
    case Opcode::Vle8FF:
    case Opcode::Vle16FF:
    case Opcode::Vle32FF:
    case Opcode::Vle64FF:
        return true;
    default: return false;
    }
}

[[nodiscard]] bool uses_scalar_rs1_for_rvv(Opcode op) noexcept {
    switch (op) {
        case Opcode::Vsetvli: case Opcode::Vsetvl:
            case Opcode::VaddVX:
            case Opcode::VsubVX:
            case Opcode::VmulVX:
            case Opcode::VdivuVX:
            case Opcode::VdivVX:
            case Opcode::VremuVX:
            case Opcode::VremVX:
            case Opcode::VandVX:
            case Opcode::VorVX:
            case Opcode::VxorVX:
            case Opcode::VminuVX:
            case Opcode::VminVX:
            case Opcode::VmaxuVX:
            case Opcode::VmaxVX:
            case Opcode::VshiftLeftVX:
            case Opcode::VshiftRightVX:
            case Opcode::VshiftRightArithmeticVX:
            case Opcode::VrgatherVX:
            case Opcode::VslideUpVX:
            case Opcode::VslideDownVX:
            case Opcode::Vslide1UpVX:
            case Opcode::Vslide1DownVX:
            case Opcode::VmseqVX:
            case Opcode::VmsneVX:
            case Opcode::VmsltuVX:
            case Opcode::VmsltVX:
            case Opcode::VmsleuVX:
            case Opcode::VmsleVX:
            case Opcode::VmsgtuVX:
            case Opcode::VmsgtVX:
            case Opcode::Vle8:
            case Opcode::Vle16:
            case Opcode::Vle32:
            case Opcode::Vle64:
            case Opcode::Vle8Strided:
            case Opcode::Vle16Strided:
            case Opcode::Vle32Strided:
            case Opcode::Vle64Strided:
            case Opcode::Vle8IndexedUnordered:
            case Opcode::Vle16IndexedUnordered:
            case Opcode::Vle32IndexedUnordered:
            case Opcode::Vle64IndexedUnordered:
            case Opcode::Vle8IndexedOrdered:
            case Opcode::Vle16IndexedOrdered:
            case Opcode::Vle32IndexedOrdered:
            case Opcode::Vle64IndexedOrdered:
            case Opcode::VleMask:
            case Opcode::VleWhole:
            case Opcode::Vle8FF:
            case Opcode::Vle16FF:
            case Opcode::Vle32FF:
            case Opcode::Vle64FF:
            case Opcode::Vse8:
            case Opcode::Vse16:
            case Opcode::Vse32:
            case Opcode::Vse64:
            case Opcode::Vse8Strided:
            case Opcode::Vse16Strided:
            case Opcode::Vse32Strided:
            case Opcode::Vse64Strided:
            case Opcode::Vse8IndexedUnordered:
            case Opcode::Vse16IndexedUnordered:
            case Opcode::Vse32IndexedUnordered:
            case Opcode::Vse64IndexedUnordered:
            case Opcode::Vse8IndexedOrdered:
            case Opcode::Vse16IndexedOrdered:
            case Opcode::Vse32IndexedOrdered:
            case Opcode::Vse64IndexedOrdered:
            case Opcode::VseMask:
            case Opcode::VseWhole:
            return true;
        default: return false;
    }
}

[[nodiscard]] bool is_vector_load_opcode(Opcode op) noexcept {
    switch (op) {
        case Opcode::Vle8:
        case Opcode::Vle16:
        case Opcode::Vle32:
        case Opcode::Vle64:
        case Opcode::Vle8Strided:
        case Opcode::Vle16Strided:
        case Opcode::Vle32Strided:
        case Opcode::Vle64Strided:
        case Opcode::Vle8IndexedUnordered:
        case Opcode::Vle16IndexedUnordered:
        case Opcode::Vle32IndexedUnordered:
        case Opcode::Vle64IndexedUnordered:
        case Opcode::Vle8IndexedOrdered:
        case Opcode::Vle16IndexedOrdered:
        case Opcode::Vle32IndexedOrdered:
        case Opcode::Vle64IndexedOrdered:
        case Opcode::VleMask:
        case Opcode::VleWhole:
        case Opcode::Vle8FF:
        case Opcode::Vle16FF:
        case Opcode::Vle32FF:
        case Opcode::Vle64FF:
        return true;
    default: return false;
    }
}
[[nodiscard]] bool is_vector_store_opcode(Opcode op) noexcept {
    switch (op) {
        case Opcode::Vse8:
        case Opcode::Vse16:
        case Opcode::Vse32:
        case Opcode::Vse64:
        case Opcode::Vse8Strided:
        case Opcode::Vse16Strided:
        case Opcode::Vse32Strided:
        case Opcode::Vse64Strided:
        case Opcode::Vse8IndexedUnordered:
        case Opcode::Vse16IndexedUnordered:
        case Opcode::Vse32IndexedUnordered:
        case Opcode::Vse64IndexedUnordered:
        case Opcode::Vse8IndexedOrdered:
        case Opcode::Vse16IndexedOrdered:
        case Opcode::Vse32IndexedOrdered:
        case Opcode::Vse64IndexedOrdered:
        case Opcode::VseMask:
        case Opcode::VseWhole:
        return true;
    default: return false;
    }
}
[[nodiscard]] bool is_vector_indexed_load(Opcode op) noexcept {
    switch (op) {
        case Opcode::Vle8IndexedUnordered:
        case Opcode::Vle16IndexedUnordered:
        case Opcode::Vle32IndexedUnordered:
        case Opcode::Vle64IndexedUnordered:
        case Opcode::Vle8IndexedOrdered:
        case Opcode::Vle16IndexedOrdered:
        case Opcode::Vle32IndexedOrdered:
        case Opcode::Vle64IndexedOrdered:
        return true;
    default: return false;
    }
}
[[nodiscard]] bool is_vector_indexed_store(Opcode op) noexcept {
    switch (op) {
        case Opcode::Vse8IndexedUnordered:
        case Opcode::Vse16IndexedUnordered:
        case Opcode::Vse32IndexedUnordered:
        case Opcode::Vse64IndexedUnordered:
        case Opcode::Vse8IndexedOrdered:
        case Opcode::Vse16IndexedOrdered:
        case Opcode::Vse32IndexedOrdered:
        case Opcode::Vse64IndexedOrdered:
        return true;
    default: return false;
    }
}

}

PipelineCPU::PipelineCPU(memory::Memory& memory) : memory_(memory) { reset(); }

PipelineCPU::PipelineCPU(memory::Memory& memory, memory::Cache& data_cache)
    : memory_(memory), data_cache_(&data_cache) { reset(); }

PipelineCPU::PipelineCPU(memory::Memory& memory, memory::CacheHierarchy& hierarchy, std::size_t core_id)
    : memory_(memory), data_hierarchy_(&hierarchy), core_id_(core_id) {
    if (core_id >= hierarchy.core_count())
        throw std::out_of_range("Cache hierarchy core index out of range");
    reset();
}

PipelineCPU::PipelineCPU(memory::Memory& memory, memory::CoherentMemory& coherent, std::size_t core_id)
    : memory_(memory), coherent_(&coherent), core_id_(core_id) {
    if (core_id >= coherent.core_count())
        throw std::out_of_range("Coherent-memory core index out of range");
    reset();
}

void PipelineCPU::set_entry_point(address_t pc) {
    if (stats_.cycles != 0 || if_id_.valid || id_ex_.valid || ex_mem_.valid ||
        mem_wb_.valid || pending_mem_wb_.valid)
        throw Error(ErrorCode::IllegalOperation, "Pipeline entry point must be set before execution");
    if ((pc & 1U) != 0)
        throw MemoryError(ErrorCode::MemoryAlignmentError, "Pipeline entry point must be halfword aligned");
    fetch_pc_ = pc;
    halted_ = false;
    stop_fetch_ = false;
    interrupt_draining_ = false;
}

void PipelineCPU::reset() {
    registers_.reset();
    fp_registers_.fill(0);
    vector_unit_.reset();
    fetch_pc_ = 0;
    halted_ = false;
    stop_fetch_ = false;
    interrupt_draining_ = false;
    predictor_.reset();
    csrs_.reset();
    stats_ = {};
    if_id_ = {};
    id_ex_ = {};
    ex_mem_ = {};
    mem_wb_ = {};
    pending_mem_wb_ = {};
    memory_wait_cycles_ = 0;
}

bool PipelineCPU::uses_rs1(Opcode op) noexcept {
    switch (op) {
    case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
    case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
    case Opcode::FsgnjxS: case Opcode::FeqS: case Opcode::FltS: case Opcode::FleS:
    case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD: case Opcode::FdivD:
    case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD: case Opcode::FsgnjnD:
    case Opcode::FsgnjxD: case Opcode::FeqD: case Opcode::FltD: case Opcode::FleD:
    case Opcode::FsqrtS: case Opcode::FsqrtD: case Opcode::FmaddS: case Opcode::FmsubS: case Opcode::FnmsubS: case Opcode::FnmaddS: case Opcode::FmaddD: case Opcode::FmsubD: case Opcode::FnmsubD: case Opcode::FnmaddD: case Opcode::FclassS: case Opcode::FclassD:
    case Opcode::FmvXW: case Opcode::FmvXD:
    case Opcode::FcvtWS: case Opcode::FcvtWUS: case Opcode::FcvtLS: case Opcode::FcvtLUS:
    case Opcode::FcvtWD: case Opcode::FcvtWUD: case Opcode::FcvtLD: case Opcode::FcvtLUD:
    case Opcode::FcvtSD: case Opcode::FcvtDS: return false;
    case Opcode::Atomic: return true;
    case Opcode::Vsetvli: case Opcode::Vsetvl: return true;
    case Opcode::Jalr: case Opcode::Beq: case Opcode::Bne: case Opcode::Blt: case Opcode::Bge:
    case Opcode::Bltu: case Opcode::Bgeu:
    case Opcode::Lb: case Opcode::Lh: case Opcode::Lw: case Opcode::Ld:
    case Opcode::Lbu: case Opcode::Lhu: case Opcode::Lwu:
    case Opcode::Sb: case Opcode::Sh: case Opcode::Sw: case Opcode::Sd:
    case Opcode::Flw: case Opcode::Fld: case Opcode::Fsw: case Opcode::Fsd:
    case Opcode::Addi: case Opcode::Slti: case Opcode::Sltiu: case Opcode::Xori:
    case Opcode::Ori: case Opcode::Andi: case Opcode::Slli: case Opcode::Srli: case Opcode::Srai:
    case Opcode::Addiw: case Opcode::Slliw: case Opcode::Srliw: case Opcode::Sraiw:
    case Opcode::Add: case Opcode::Sub: case Opcode::Sll: case Opcode::Slt: case Opcode::Sltu:
    case Opcode::Xor: case Opcode::Srl: case Opcode::Sra: case Opcode::Or: case Opcode::And:
    case Opcode::Mul: case Opcode::Mulh: case Opcode::Mulhsu: case Opcode::Mulhu:
    case Opcode::Div: case Opcode::Divu: case Opcode::Rem: case Opcode::Remu:
    case Opcode::Mulw: case Opcode::Divw: case Opcode::Divuw: case Opcode::Remw: case Opcode::Remuw:
    case Opcode::Csrrw: case Opcode::Csrrs: case Opcode::Csrrc:
    case Opcode::FmvWX: case Opcode::FmvDX:
    case Opcode::FcvtSW: case Opcode::FcvtSWU: case Opcode::FcvtSL: case Opcode::FcvtSLU:
    case Opcode::FcvtDW: case Opcode::FcvtDWU: case Opcode::FcvtDL: case Opcode::FcvtDLU:
    case Opcode::Addw: case Opcode::Subw: case Opcode::Sllw: case Opcode::Srlw: case Opcode::Sraw:
        return true;
    default: return false;
    }
}
bool PipelineCPU::uses_rs2(Opcode op) noexcept {
    switch (op) {
    case Opcode::Flw: case Opcode::Fld: case Opcode::Fsw: case Opcode::Fsd:
    case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
    case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
    case Opcode::FsgnjxS: case Opcode::FeqS: case Opcode::FltS: case Opcode::FleS:
    case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD: case Opcode::FdivD:
    case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD: case Opcode::FsgnjnD:
    case Opcode::FsgnjxD: case Opcode::FeqD: case Opcode::FltD: case Opcode::FleD:
    case Opcode::FsqrtS: case Opcode::FsqrtD: case Opcode::FmvXW: case Opcode::FmvXD:
    case Opcode::FmvWX: case Opcode::FmvDX: return false;
    case Opcode::Atomic: return true;
    case Opcode::Vsetvl: return true;
    case Opcode::Vle8Strided:
    case Opcode::Vle16Strided:
    case Opcode::Vle32Strided:
    case Opcode::Vle64Strided:
    case Opcode::Vse8Strided:
    case Opcode::Vse16Strided:
    case Opcode::Vse32Strided:
    case Opcode::Vse64Strided:
        return true;
    case Opcode::Beq: case Opcode::Bne: case Opcode::Blt: case Opcode::Bge:
    case Opcode::Bltu: case Opcode::Bgeu: case Opcode::Sb: case Opcode::Sh: case Opcode::Sw: case Opcode::Sd:
    case Opcode::Add: case Opcode::Sub: case Opcode::Sll: case Opcode::Slt: case Opcode::Sltu:
    case Opcode::Xor: case Opcode::Srl: case Opcode::Sra: case Opcode::Or: case Opcode::And:
    case Opcode::Mul: case Opcode::Mulh: case Opcode::Mulhsu: case Opcode::Mulhu:
    case Opcode::Div: case Opcode::Divu: case Opcode::Rem: case Opcode::Remu:
    case Opcode::Mulw: case Opcode::Divw: case Opcode::Divuw: case Opcode::Remw: case Opcode::Remuw:
    case Opcode::Addw: case Opcode::Subw: case Opcode::Sllw: case Opcode::Srlw: case Opcode::Sraw:
        return true;
    default: return false;
    }
}
bool PipelineCPU::writes_register(Opcode op) noexcept {
    switch (op) {
    case Opcode::Flw: case Opcode::Fld: case Opcode::Fsw: case Opcode::Fsd:
    case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
    case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
    case Opcode::FsgnjxS: case Opcode::FeqS: case Opcode::FltS: case Opcode::FleS:
    case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD: case Opcode::FdivD:
    case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD: case Opcode::FsgnjnD:
    case Opcode::FsgnjxD: case Opcode::FeqD: case Opcode::FltD: case Opcode::FleD:
        return false;
    case Opcode::Atomic: return true;
    case Opcode::Lui: case Opcode::Auipc: case Opcode::Jal: case Opcode::Jalr:
    case Opcode::Lb: case Opcode::Lh: case Opcode::Lw: case Opcode::Ld:
    case Opcode::Lbu: case Opcode::Lhu: case Opcode::Lwu:
    case Opcode::Addi: case Opcode::Slti: case Opcode::Sltiu:
    case Opcode::Xori: case Opcode::Ori: case Opcode::Andi:
    case Opcode::Slli: case Opcode::Srli: case Opcode::Srai:
    case Opcode::Add: case Opcode::Sub: case Opcode::Sll: case Opcode::Slt:
    case Opcode::Sltu: case Opcode::Xor: case Opcode::Srl: case Opcode::Sra:
    case Opcode::Or: case Opcode::And:
    case Opcode::Mul: case Opcode::Mulh: case Opcode::Mulhsu: case Opcode::Mulhu:
    case Opcode::Div: case Opcode::Divu: case Opcode::Rem: case Opcode::Remu:
    case Opcode::Mulw: case Opcode::Divw: case Opcode::Divuw: case Opcode::Remw: case Opcode::Remuw:
    case Opcode::Addiw: case Opcode::Slliw: case Opcode::Srliw: case Opcode::Sraiw:
    case Opcode::Csrrw: case Opcode::Csrrs: case Opcode::Csrrc:
    case Opcode::Vsetvli: case Opcode::Vsetivli: case Opcode::Vsetvl:
    case Opcode::VcpopM: case Opcode::VfirstM:
    case Opcode::Csrrwi: case Opcode::Csrrsi: case Opcode::Csrrci:
    case Opcode::FclassS: case Opcode::FclassD: case Opcode::FmvXW: case Opcode::FmvXD:
    case Opcode::FcvtWS: case Opcode::FcvtWUS: case Opcode::FcvtLS: case Opcode::FcvtLUS:
    case Opcode::FcvtWD: case Opcode::FcvtWUD: case Opcode::FcvtLD: case Opcode::FcvtLUD:
    case Opcode::Addw: case Opcode::Subw: case Opcode::Sllw: case Opcode::Srlw: case Opcode::Sraw:
        return true;
    default: return false;
    }
}
bool PipelineCPU::is_load(Opcode op) noexcept {
    return op == Opcode::Flw || op == Opcode::Fld || op == Opcode::Atomic || op == Opcode::Lb || op == Opcode::Lh || op == Opcode::Lw ||
        op == Opcode::Ld || op == Opcode::Lbu || op == Opcode::Lhu || op == Opcode::Lwu;
}
bool PipelineCPU::is_store(Opcode op) noexcept {
    return op == Opcode::Fsw || op == Opcode::Fsd || op == Opcode::Sb || op == Opcode::Sh || op == Opcode::Sw || op == Opcode::Sd;
}

u64 PipelineCPU::read_fp_register(u8 index) const {
    if (index >= fp_registers_.size())
        throw std::out_of_range("Floating-point register index out of range");
    return fp_registers_[index];
}

void PipelineCPU::write_fp_register(u8 index, u64 value) {
    if (index >= fp_registers_.size())
        throw std::out_of_range("Floating-point register index out of range");
    fp_registers_[index] = value;
}

memory::CacheRead<u8> PipelineCPU::read_data8(address_t address) {
    if (data_hierarchy_) return data_hierarchy_->read8(core_id_, address);
    if (data_cache_) return data_cache_->read8(address);
    if (coherent_) return {coherent_->read8(core_id_, address), 1};
    return {memory_.read8(address), 1};
}
memory::CacheRead<u16> PipelineCPU::read_data16(address_t address) {
    if (data_hierarchy_) return data_hierarchy_->read16(core_id_, address);
    if (data_cache_) return data_cache_->read16(address);
    if (coherent_) return {coherent_->read16(core_id_, address), 1};
    return {memory_.read16(address), 1};
}
memory::CacheRead<u32> PipelineCPU::read_data32(address_t address) {
    if (data_hierarchy_) return data_hierarchy_->read32(core_id_, address);
    if (data_cache_) return data_cache_->read32(address);
    if (coherent_) return {coherent_->read32(core_id_, address), 1};
    return {memory_.read32(address), 1};
}
memory::CacheRead<u64> PipelineCPU::read_data64(address_t address) {
    if (data_hierarchy_) return data_hierarchy_->read64(core_id_, address);
    if (data_cache_) return data_cache_->read64(address);
    if (coherent_) return {coherent_->read64(core_id_, address), 1};
    return {memory_.read64(address), 1};
}
cycle_t PipelineCPU::write_data8(address_t address, u8 value) {
    if (data_hierarchy_) return data_hierarchy_->write8(core_id_, address, value);
    if (data_cache_) return data_cache_->write8(address, value);
    if (coherent_) { coherent_->write8(core_id_, address, value); return 1; }
    memory_.write8(address, value); return 1;
}
cycle_t PipelineCPU::write_data16(address_t address, u16 value) {
    if (data_hierarchy_) return data_hierarchy_->write16(core_id_, address, value);
    if (data_cache_) return data_cache_->write16(address, value);
    if (coherent_) { coherent_->write16(core_id_, address, value); return 1; }
    memory_.write16(address, value); return 1;
}
cycle_t PipelineCPU::write_data32(address_t address, u32 value) {
    if (data_hierarchy_) return data_hierarchy_->write32(core_id_, address, value);
    if (data_cache_) return data_cache_->write32(address, value);
    if (coherent_) { coherent_->write32(core_id_, address, value); return 1; }
    memory_.write32(address, value); return 1;
}
cycle_t PipelineCPU::write_data64(address_t address, u64 value) {
    if (data_hierarchy_) return data_hierarchy_->write64(core_id_, address, value);
    if (data_cache_) return data_cache_->write64(address, value);
    if (coherent_) { coherent_->write64(core_id_, address, value); return 1; }
    memory_.write64(address, value); return 1;
}

u64 PipelineCPU::writeback_value(const Latch& latch) const {
    return latch.result;
}

bool PipelineCPU::writes_fp_register(Opcode op) noexcept {
    switch (op) {
    case Opcode::Flw: case Opcode::Fld: case Opcode::FsqrtS: case Opcode::FsqrtD:
    case Opcode::FmaddS: case Opcode::FmsubS: case Opcode::FnmsubS: case Opcode::FnmaddS: case Opcode::FmaddD: case Opcode::FmsubD: case Opcode::FnmsubD: case Opcode::FnmaddD:
    case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
    case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
    case Opcode::FsgnjxS:
    case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD: case Opcode::FdivD:
    case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD: case Opcode::FsgnjnD:
    case Opcode::FsgnjxD: case Opcode::FmvWX: case Opcode::FmvDX:
    case Opcode::FcvtSW: case Opcode::FcvtSWU: case Opcode::FcvtSL: case Opcode::FcvtSLU:
    case Opcode::FcvtDW: case Opcode::FcvtDWU: case Opcode::FcvtDL: case Opcode::FcvtDLU:
    case Opcode::FcvtSD: case Opcode::FcvtDS: return true;
    default: return false;
    }
}
bool PipelineCPU::uses_fp_rs1(Opcode op) noexcept {
    switch (op) {
    case Opcode::FmaddS: case Opcode::FmsubS: case Opcode::FnmsubS: case Opcode::FnmaddS: case Opcode::FmaddD: case Opcode::FmsubD: case Opcode::FnmsubD: case Opcode::FnmaddD:
    case Opcode::FsqrtS: case Opcode::FsqrtD:
    case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
    case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
    case Opcode::FsgnjxS: case Opcode::FeqS: case Opcode::FltS: case Opcode::FleS:
    case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD: case Opcode::FdivD:
    case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD: case Opcode::FsgnjnD:
    case Opcode::FsgnjxD: case Opcode::FeqD: case Opcode::FltD: case Opcode::FleD:
    case Opcode::FclassS: case Opcode::FclassD: case Opcode::FmvXW: case Opcode::FmvXD:
    case Opcode::FcvtWS: case Opcode::FcvtWUS: case Opcode::FcvtLS: case Opcode::FcvtLUS:
    case Opcode::FcvtWD: case Opcode::FcvtWUD: case Opcode::FcvtLD: case Opcode::FcvtLUD:
    case Opcode::FcvtSD: case Opcode::FcvtDS: return true;
    default: return false;
    }
}
bool PipelineCPU::uses_fp_rs2(Opcode op) noexcept {
    switch (op) {
    case Opcode::FmaddS: case Opcode::FmsubS: case Opcode::FnmsubS: case Opcode::FnmaddS: case Opcode::FmaddD: case Opcode::FmsubD: case Opcode::FnmsubD: case Opcode::FnmaddD:
    case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
    case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
    case Opcode::FsgnjxS: case Opcode::FeqS: case Opcode::FltS: case Opcode::FleS:
    case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD: case Opcode::FdivD:
    case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD: case Opcode::FsgnjnD:
    case Opcode::FsgnjxD: case Opcode::FeqD: case Opcode::FltD: case Opcode::FleD:
    case Opcode::Fsw: case Opcode::Fsd: return true;
    default: return false;
    }
}
bool PipelineCPU::drained() const noexcept {
    return !if_id_.valid && !id_ex_.valid && !ex_mem_.valid && !mem_wb_.valid &&
        !pending_mem_wb_.valid && memory_wait_cycles_ == 0;
}

void PipelineCPU::tick() {
    if (halted_ && drained()) return;
    ++stats_.cycles;

    // WB: architectural register updates happen only at the end of the pipeline.
    if (mem_wb_.valid) {
        if (trace_ != nullptr) {
            trace_->record({stats_.cycles, "cpu", "retire",
                std::numeric_limits<u32>::max(), std::numeric_limits<u32>::max(),
                mem_wb_.pc, 0, mem_wb_.instruction.raw});
        }
        if (mem_wb_.writes_fp) fp_registers_[mem_wb_.instruction.rd] = mem_wb_.result;
        else if (mem_wb_.writes_rd) registers_.write(mem_wb_.instruction.rd, writeback_value(mem_wb_));
        if (mem_wb_.fp_flags != 0)
            csrs_.write(CSRFile::FFLAGS, csrs_.read(CSRFile::FFLAGS) | mem_wb_.fp_flags);
        if (mem_wb_.halt) halted_ = true;
        ++stats_.retired;
    }
    csrs_.set_counters(stats_.cycles, stats_.retired);

    // Machine interrupts are accepted only at an architectural instruction
    // boundary. Stop fetching as soon as one is observed, then let every older
    // instruction (including a variable-latency MEM operation) retire before
    // recording mepc and redirecting to the handler.
    u64 interrupt_cause = 0;
    if (!halted_ && !interrupt_draining_ &&
        csrs_.pending_interrupt(interrupt_cause)) {
        interrupt_draining_ = true;
        stop_fetch_ = true;
    }
    if (halted_) {
        interrupt_draining_ = false;
    } else if (interrupt_draining_ && !if_id_.valid && !id_ex_.valid &&
               !ex_mem_.valid && !pending_mem_wb_.valid &&
               memory_wait_cycles_ == 0) {
        if (csrs_.pending_interrupt(interrupt_cause)) {
            fetch_pc_ = csrs_.enter_interrupt(interrupt_cause, fetch_pc_);
            ++stats_.traps;
            if (trace_ != nullptr) {
                trace_->record({stats_.cycles, "cpu", "interrupt",
                    std::numeric_limits<u32>::max(), std::numeric_limits<u32>::max(),
                    csrs_.read(CSRFile::MEPC), 0, csrs_.read(CSRFile::MCAUSE)});
            }
        }
        interrupt_draining_ = false;
        stop_fetch_ = false;
    }

    // A variable-latency data access freezes the pipeline behind MEM.
    if (memory_wait_cycles_ != 0) {
        if (trace_ != nullptr) {
            trace_->record({stats_.cycles, "cpu", "memory_stall",
                std::numeric_limits<u32>::max(), std::numeric_limits<u32>::max(),
                pending_mem_wb_.pc, pending_mem_wb_.address, memory_wait_cycles_});
        }
        --memory_wait_cycles_;
        ++stats_.memory_stall_cycles;
        if (memory_wait_cycles_ == 0) {
            mem_wb_ = pending_mem_wb_;
            pending_mem_wb_ = {};
            ex_mem_ = {};
        } else {
            mem_wb_ = {};
        }
        return;
    }

    Latch next_mem_wb{};
    Latch next_ex_mem{};
    Latch next_id_ex{};
    Latch next_if_id{};
    bool redirect = false;
    bool squash_younger = false;
    bool trap_in_mem = false;
    address_t redirect_target = 0;

    // MEM: access backing memory directly, or use the configured data cache.
    if (ex_mem_.valid) {
        next_mem_wb = ex_mem_;
        const address_t address = ex_mem_.address;
        address_t fault_address = address;
        const auto ensure_alignment = [&](std::size_t width) {
            if (width > 1U && (address & static_cast<address_t>(width - 1U)) != 0)
                throw MemoryError(ErrorCode::MemoryAlignmentError, "Misaligned data access");
        };
        cycle_t access_latency = 1;
        try {
        switch (ex_mem_.instruction.opcode) {
        case Opcode::Lb: {
            const auto r = read_data8(address);
            next_mem_wb.result = std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int8_t>(r.value)));
            access_latency = r.latency;
            break;
        }
        case Opcode::Lh: {
            ensure_alignment(2);
            const auto r = read_data16(address);
            next_mem_wb.result = std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int16_t>(r.value)));
            access_latency = r.latency;
            break;
        }
        case Opcode::Lw: {
            ensure_alignment(4);
            const auto r = read_data32(address);
            next_mem_wb.result = signed_word(r.value);
            access_latency = r.latency;
            break;
        }
        case Opcode::Ld: {
            ensure_alignment(8);
            const auto r = read_data64(address);
            next_mem_wb.result = r.value;
            access_latency = r.latency;
            break;
        }
        case Opcode::Flw: {
            ensure_alignment(4);
            const auto r = read_data32(address);
            next_mem_wb.result = FPU::box_single(r.value);
            access_latency = r.latency;
            break;
        }
        case Opcode::Fld: {
            ensure_alignment(8);
            const auto r = read_data64(address);
            next_mem_wb.result = r.value;
            access_latency = r.latency;
            break;
        }
        case Opcode::Fsw:
            ensure_alignment(4);
            access_latency = write_data32(address, static_cast<u32>(ex_mem_.store_value));
            break;
        case Opcode::Fsd:
            ensure_alignment(8);
            access_latency = write_data64(address, ex_mem_.store_value);
            break;
        case Opcode::Lbu: {
            const auto r = read_data8(address);
            next_mem_wb.result = r.value;
            access_latency = r.latency;
            break;
        }
        case Opcode::Lhu: {
            ensure_alignment(2);
            const auto r = read_data16(address);
            next_mem_wb.result = r.value;
            access_latency = r.latency;
            break;
        }
        case Opcode::Lwu: {
            ensure_alignment(4);
            const auto r = read_data32(address);
            next_mem_wb.result = r.value;
            access_latency = r.latency;
            break;
        }
        case Opcode::Sb:
            access_latency = write_data8(address, static_cast<u8>(ex_mem_.store_value));
            break;
        case Opcode::Sh:
            ensure_alignment(2);
            access_latency = write_data16(address, static_cast<u16>(ex_mem_.store_value));
            break;
        case Opcode::Sw:
            ensure_alignment(4);
            access_latency = write_data32(address, static_cast<u32>(ex_mem_.store_value));
            break;
        case Opcode::Sd:
            ensure_alignment(8);
            access_latency = write_data64(address, ex_mem_.store_value);
            break;
        case Opcode::Atomic: {
            if (!coherent_) throw DecodeError("RV64A pipeline execution requires coherent memory");
            const std::size_t width = ex_mem_.instruction.funct3 == 2 ? 4U : 8U;
            ensure_alignment(width);
            const u8 operation = static_cast<u8>((ex_mem_.instruction.raw >> 27U) & 0x1FU);
            if (operation == 0b00010) {
                next_mem_wb.result = coherent_->load_reserved(core_id_, address, width);
            } else if (operation == 0b00011) {
                next_mem_wb.result = coherent_->store_conditional(core_id_, address, ex_mem_.store_value, width);
            } else {
                using Atomic = memory::CoherentMemory::AtomicOp;
                Atomic op = Atomic::Add;
                switch (operation) {
                case 0b00000: op = Atomic::Add; break;
                case 0b00001: op = Atomic::Swap; break;
                case 0b00100: op = Atomic::Xor; break;
                case 0b01000: op = Atomic::Or; break;
                case 0b01100: op = Atomic::And; break;
                case 0b10000: op = Atomic::Min; break;
                case 0b10100: op = Atomic::Max; break;
                case 0b11000: op = Atomic::MinUnsigned; break;
                case 0b11100: op = Atomic::MaxUnsigned; break;
                default: throw DecodeError("Unsupported RV64A operation");
                }
                next_mem_wb.result = coherent_->atomic_rmw(core_id_, address, ex_mem_.store_value, width, op);
            }
            break;
        }


        case Opcode::Vle8:
        case Opcode::Vle16:
        case Opcode::Vle32:
        case Opcode::Vle64:
        case Opcode::Vle8Strided:
        case Opcode::Vle16Strided:
        case Opcode::Vle32Strided:
        case Opcode::Vle64Strided:
        case Opcode::Vse8:
        case Opcode::Vse16:
        case Opcode::Vse32:
        case Opcode::Vse64:
        case Opcode::Vse8Strided:
        case Opcode::Vse16Strided:
        case Opcode::Vse32Strided:
        case Opcode::Vse64Strided:
        case Opcode::Vle8IndexedUnordered:
        case Opcode::Vle16IndexedUnordered:
        case Opcode::Vle32IndexedUnordered:
        case Opcode::Vle64IndexedUnordered:
        case Opcode::Vle8IndexedOrdered:
        case Opcode::Vle16IndexedOrdered:
        case Opcode::Vle32IndexedOrdered:
        case Opcode::Vle64IndexedOrdered:
        case Opcode::Vse8IndexedUnordered:
        case Opcode::Vse16IndexedUnordered:
        case Opcode::Vse32IndexedUnordered:
        case Opcode::Vse64IndexedUnordered:
        case Opcode::Vse8IndexedOrdered:
        case Opcode::Vse16IndexedOrdered:
        case Opcode::Vse32IndexedOrdered:
        case Opcode::Vse64IndexedOrdered:
        case Opcode::VleMask:
        case Opcode::VseMask:
        case Opcode::VleWhole:
        case Opcode::VseWhole:
        case Opcode::Vle8FF:
        case Opcode::Vle16FF:
        case Opcode::Vle32FF:
        case Opcode::Vle64FF: {
            const Instruction& ins = ex_mem_.instruction;
            const bool store = is_vector_store_opcode(ins.opcode);
            const bool indexed = is_vector_indexed_load(ins.opcode) ||
                is_vector_indexed_store(ins.opcode);
            const bool whole = ins.opcode == Opcode::VleWhole || ins.opcode == Opcode::VseWhole;
            const bool mask_memory = ins.opcode == Opcode::VleMask || ins.opcode == Opcode::VseMask;
            const bool fault_first = ins.opcode == Opcode::Vle8FF || ins.opcode == Opcode::Vle16FF ||
                ins.opcode == Opcode::Vle32FF || ins.opcode == Opcode::Vle64FF;
            const bool strided = !indexed && (ins.opcode == Opcode::Vle8Strided ||
                ins.opcode == Opcode::Vle16Strided || ins.opcode == Opcode::Vle32Strided ||
                ins.opcode == Opcode::Vle64Strided || ins.opcode == Opcode::Vse8Strided ||
                ins.opcode == Opcode::Vse16Strided || ins.opcode == Opcode::Vse32Strided ||
                ins.opcode == Opcode::Vse64Strided);
            const std::size_t encoded_width = ins.funct3 == 0U ? 1U :
                ins.funct3 == 5U ? 2U : ins.funct3 == 6U ? 4U : 8U;
            const std::size_t data_width = indexed ? vector_unit_.element_bytes() : encoded_width;
            const i64 stride = strided ? std::bit_cast<i64>(ex_mem_.store_value) :
                static_cast<i64>(data_width);
            auto read_element = [this, &fault_address, &access_latency]
                (address_t at, std::size_t width) -> u64 {
                fault_address = at;
                if (width == 1U) { const auto r = read_data8(at); access_latency = std::max(access_latency, r.latency); return r.value; }
                if (width == 2U) { const auto r = read_data16(at); access_latency = std::max(access_latency, r.latency); return r.value; }
                if (width == 4U) { const auto r = read_data32(at); access_latency = std::max(access_latency, r.latency); return r.value; }
                const auto r = read_data64(at); access_latency = std::max(access_latency, r.latency); return r.value;
            };
            auto write_element = [this, &fault_address, &access_latency]
                (address_t at, u64 value, std::size_t width) {
                fault_address = at;
                if (width == 1U) access_latency = std::max(access_latency, write_data8(at, static_cast<u8>(value)));
                else if (width == 2U) access_latency = std::max(access_latency, write_data16(at, static_cast<u16>(value)));
                else if (width == 4U) access_latency = std::max(access_latency, write_data32(at, static_cast<u32>(value)));
                else access_latency = std::max(access_latency, write_data64(at, value));
            };
            const bool unmasked = ((ins.raw >> 25U) & 1U) != 0;
            if (whole || mask_memory) {
                if (mask_memory) {
                    if (!store) vector_unit_.load_mask(ins.rd, address, [this, &fault_address, &access_latency](address_t at) -> u8 {
                        fault_address = at; const auto r = read_data8(at);
                        access_latency = std::max(access_latency, r.latency); return r.value;
                    });
                    else vector_unit_.store_mask(ins.rd, address, [this, &fault_address, &access_latency](address_t at, u8 value) {
                        fault_address = at; access_latency = std::max(access_latency, write_data8(at, value));
                    });
                } else {
                    const std::size_t nregs = static_cast<std::size_t>((ins.raw >> 29U) & 7U) + 1U;
                    if (!store) vector_unit_.load_whole_registers(ins.rd, address, nregs, encoded_width,
                        [this, &fault_address, &access_latency](address_t at, std::size_t width) -> u64 {
                            fault_address = at;
                            if (width == 1U) { const auto r = read_data8(at); access_latency = std::max(access_latency, r.latency); return r.value; }
                            if (width == 2U) { const auto r = read_data16(at); access_latency = std::max(access_latency, r.latency); return r.value; }
                            if (width == 4U) { const auto r = read_data32(at); access_latency = std::max(access_latency, r.latency); return r.value; }
                            const auto r = read_data64(at); access_latency = std::max(access_latency, r.latency); return r.value;
                        });
                    else vector_unit_.store_whole_registers(ins.rd, address, nregs, encoded_width,
                        [this, &fault_address, &access_latency](address_t at, u64 value, std::size_t width) {
                            fault_address = at;
                            if (width == 1U) access_latency = std::max(access_latency, write_data8(at, static_cast<u8>(value)));
                            else if (width == 2U) access_latency = std::max(access_latency, write_data16(at, static_cast<u16>(value)));
                            else if (width == 4U) access_latency = std::max(access_latency, write_data32(at, static_cast<u32>(value)));
                            else access_latency = std::max(access_latency, write_data64(at, value));
                        });
                }
            } else if (indexed) {
                if (!store) vector_unit_.load_indexed(ins.rd, address, ins.rs2, encoded_width, read_element, unmasked);
                else vector_unit_.store_indexed(ins.rd, address, ins.rs2, encoded_width, write_element, unmasked);
            } else if (fault_first) {
                vector_unit_.load_fault_only_first(ins.rd, address, data_width, read_element, unmasked);
            } else if (!store) {
                vector_unit_.load_elements(ins.rd, address, stride, data_width, read_element, unmasked);
            } else {
                vector_unit_.store_elements(ins.rd, address, stride, data_width, write_element, unmasked);
            }
            break;
        }
        default: break;
        }
        } catch (const Error& error) {
            const Opcode memory_op = ex_mem_.instruction.opcode;
            const bool load = is_load(memory_op) || is_vector_load_opcode(memory_op);
            const bool store = is_store(memory_op) || is_vector_store_opcode(memory_op);
            if (error.code() == ErrorCode::IllegalOperation ||
                error.code() == ErrorCode::InvalidInstruction) {
                redirect_target = csrs_.enter_trap(
                    TrapCause::IllegalInstruction, ex_mem_.pc, ex_mem_.instruction.raw);
                redirect = true;
                trap_in_mem = true;
                ++stats_.traps;
                if (trace_ != nullptr) {
                    trace_->record({stats_.cycles, "cpu", "trap",
                        std::numeric_limits<u32>::max(), std::numeric_limits<u32>::max(),
                        ex_mem_.pc, ex_mem_.instruction.raw,
                        static_cast<u64>(TrapCause::IllegalInstruction)});
                }
            } else {
                TrapCause cause = TrapCause::LoadAccessFault;
                if (error.code() == ErrorCode::MemoryAlignmentError) {
                    cause = load ? TrapCause::LoadAddressMisaligned :
                        (store ? TrapCause::StoreAddressMisaligned : TrapCause::LoadAccessFault);
                } else if (error.code() == ErrorCode::OutOfBounds ||
                           error.code() == ErrorCode::MemoryAccessViolation) {
                    cause = load ? TrapCause::LoadAccessFault :
                        (store ? TrapCause::StoreAccessFault : TrapCause::LoadAccessFault);
                } else {
                    throw;
                }
                redirect_target = csrs_.enter_trap(cause, ex_mem_.pc, fault_address);
                redirect = true;
                trap_in_mem = true;
                ++stats_.traps;
                if (trace_ != nullptr) {
                    trace_->record({stats_.cycles, "cpu", "trap",
                        std::numeric_limits<u32>::max(), std::numeric_limits<u32>::max(),
                        ex_mem_.pc, fault_address, static_cast<u64>(cause)});
                }
            }
            next_mem_wb = {};
        }
        if (!trap_in_mem && trace_ != nullptr &&
            (is_load(ex_mem_.instruction.opcode) || is_store(ex_mem_.instruction.opcode) ||
             is_vector_load_opcode(ex_mem_.instruction.opcode) || is_vector_store_opcode(ex_mem_.instruction.opcode))) {
            trace_->record({stats_.cycles, "cpu",
                (is_load(ex_mem_.instruction.opcode) || is_vector_load_opcode(ex_mem_.instruction.opcode)) ? "memory_read" : "memory_write",
                std::numeric_limits<u32>::max(), std::numeric_limits<u32>::max(),
                ex_mem_.pc, fault_address,
                (is_load(ex_mem_.instruction.opcode) || is_vector_load_opcode(ex_mem_.instruction.opcode)) ? next_mem_wb.result : ex_mem_.store_value});
        }
        if (!trap_in_mem && (data_cache_ || data_hierarchy_) && access_latency > 1) {
            pending_mem_wb_ = next_mem_wb;
            memory_wait_cycles_ = access_latency - 1;
            mem_wb_ = {};
            return;
        }
    }

    // EX: resolve operands with EX/MEM then MEM/WB forwarding.
    if (!trap_in_mem && id_ex_.valid) {
        next_ex_mem = id_ex_;
        const Opcode op = id_ex_.instruction.opcode;
        u64 lhs = id_ex_.lhs;
        u64 rhs_reg = id_ex_.rhs;
        u64 store_value = id_ex_.store_value;
        const u8 rs1 = id_ex_.instruction.rs1;
        const u8 rs2 = id_ex_.instruction.rs2;

        if ((uses_rs1(op) || uses_scalar_rs1_for_rvv(op)) && rs1 != 0) {
            if (ex_mem_.valid && ex_mem_.writes_rd && !ex_mem_.is_load &&
                ex_mem_.instruction.rd == rs1) lhs = ex_mem_.result;
            else if (mem_wb_.valid && mem_wb_.writes_rd &&
                     mem_wb_.instruction.rd == rs1) lhs = writeback_value(mem_wb_);
        }
        if (uses_rs2(op) && rs2 != 0) {
            if (ex_mem_.valid && ex_mem_.writes_rd && !ex_mem_.is_load &&
                ex_mem_.instruction.rd == rs2) rhs_reg = ex_mem_.result;
            else if (mem_wb_.valid && mem_wb_.writes_rd &&
                     mem_wb_.instruction.rd == rs2) rhs_reg = writeback_value(mem_wb_);
            store_value = rhs_reg;
        }

        const u64 imm = immediate_bits(id_ex_.instruction.immediate);
        u64 result = 0;
        switch (op) {
        case Opcode::Lui: result = imm; break;
        case Opcode::Auipc: result = id_ex_.pc + imm; break;
        case Opcode::Jal:
            result = id_ex_.pc + id_ex_.instruction_length;
            redirect_target = id_ex_.pc + imm;
            redirect = id_ex_.predicted_next_pc != redirect_target ||
                (redirect_target & 1U) != 0;
            break;
        case Opcode::Jalr:
            result = id_ex_.pc + id_ex_.instruction_length;
            redirect_target = (lhs + imm) & ~u64{1};
            predictor_.update(id_ex_.pc, true, redirect_target, id_ex_.predicted_next_pc == redirect_target);
            redirect = id_ex_.predicted_next_pc != redirect_target ||
                (redirect_target & 1U) != 0;
            break;
        case Opcode::Beq: case Opcode::Bne: case Opcode::Blt:
        case Opcode::Bge: case Opcode::Bltu: case Opcode::Bgeu: {
            bool taken = false;
            if (op == Opcode::Beq) taken = lhs == rhs_reg;
            else if (op == Opcode::Bne) taken = lhs != rhs_reg;
            else if (op == Opcode::Blt) taken = std::bit_cast<i64>(lhs) < std::bit_cast<i64>(rhs_reg);
            else if (op == Opcode::Bge) taken = std::bit_cast<i64>(lhs) >= std::bit_cast<i64>(rhs_reg);
            else if (op == Opcode::Bltu) taken = lhs < rhs_reg;
            else taken = lhs >= rhs_reg;
            const address_t target = id_ex_.pc + imm;
            const address_t actual_next = taken ? target : id_ex_.pc + id_ex_.instruction_length;
            predictor_.update(id_ex_.pc, taken, target, id_ex_.predicted_next_pc == actual_next);
            redirect = id_ex_.predicted_next_pc != actual_next ||
                (taken && (target & 1U) != 0);
            redirect_target = actual_next;
            break;
        }
        case Opcode::Addi: case Opcode::Slti: case Opcode::Sltiu: case Opcode::Xori:
        case Opcode::Ori: case Opcode::Andi: case Opcode::Slli: case Opcode::Srli: case Opcode::Srai:
            result = ALU::execute(op, lhs, imm); break;
        case Opcode::Add: case Opcode::Sub: case Opcode::Sll: case Opcode::Slt:
        case Opcode::Sltu: case Opcode::Xor: case Opcode::Srl: case Opcode::Sra:
        case Opcode::Or: case Opcode::And:
        case Opcode::Mul: case Opcode::Mulh: case Opcode::Mulhsu: case Opcode::Mulhu:
        case Opcode::Div: case Opcode::Divu: case Opcode::Rem: case Opcode::Remu:
        case Opcode::Mulw: case Opcode::Divw: case Opcode::Divuw: case Opcode::Remw: case Opcode::Remuw:
            result = ALU::execute(op, lhs, rhs_reg); break;
        case Opcode::Addiw: result = signed_word(static_cast<u32>(lhs + imm)); break;
        case Opcode::Slliw: result = signed_word(static_cast<u32>(lhs) << (imm & 31U)); break;
        case Opcode::Srliw: result = signed_word(static_cast<u32>(lhs) >> (imm & 31U)); break;
        case Opcode::Sraiw: result = signed_word(std::bit_cast<u32>(std::bit_cast<std::int32_t>(static_cast<u32>(lhs)) >> (imm & 31U))); break;
        case Opcode::Addw: result = signed_word(static_cast<u32>(lhs + rhs_reg)); break;
        case Opcode::Subw: result = signed_word(static_cast<u32>(lhs - rhs_reg)); break;
        case Opcode::Sllw: result = signed_word(static_cast<u32>(lhs) << (rhs_reg & 31U)); break;
        case Opcode::Srlw: result = signed_word(static_cast<u32>(lhs) >> (rhs_reg & 31U)); break;
        case Opcode::Sraw: result = signed_word(std::bit_cast<u32>(std::bit_cast<std::int32_t>(static_cast<u32>(lhs)) >> (rhs_reg & 31U))); break;
        case Opcode::Lb: case Opcode::Lh: case Opcode::Lw: case Opcode::Ld:
        case Opcode::Lbu: case Opcode::Lhu: case Opcode::Lwu:
        case Opcode::Sb: case Opcode::Sh: case Opcode::Sw: case Opcode::Sd: case Opcode::Atomic:
            next_ex_mem.address = lhs + imm;
            next_ex_mem.store_value = store_value;
            break;
        case Opcode::Csrrw: case Opcode::Csrrs: case Opcode::Csrrc:
        case Opcode::Csrrwi: case Opcode::Csrrsi: case Opcode::Csrrci: {
            const u16 csr = static_cast<u16>(id_ex_.instruction.raw >> 20U);
            const bool immediate = op == Opcode::Csrrwi || op == Opcode::Csrrsi || op == Opcode::Csrrci;
            const u64 source = immediate ? id_ex_.instruction.rs1 : lhs;
            try {
                const bool vector_csr = csr == RVVUnit::VSTART || csr == RVVUnit::VXSAT ||
                    csr == RVVUnit::VXRM || csr == RVVUnit::VCSR || csr == RVVUnit::VL ||
                    csr == RVVUnit::VTYPE || csr == RVVUnit::VLENB;
                const u64 old_value = vector_csr ? vector_unit_.read_csr(csr) : csrs_.read(csr);
                bool write_csr = true;
                u64 new_value = source;
                if (op == Opcode::Csrrs || op == Opcode::Csrrsi) {
                    new_value = old_value | source;
                    write_csr = source != 0;
                } else if (op == Opcode::Csrrc || op == Opcode::Csrrci) {
                    new_value = old_value & ~source;
                    write_csr = source != 0;
                }
                if (write_csr) { if (vector_csr) vector_unit_.write_csr(csr, new_value); else csrs_.write(csr, new_value); }
                result = old_value;
            } catch (const Error&) {
                redirect_target = csrs_.enter_trap(TrapCause::IllegalInstruction,
                    id_ex_.pc, id_ex_.instruction.raw);
                redirect = true;
                next_ex_mem.valid = false;
                ++stats_.traps;
            }
            break;
        }
        case Opcode::Mret:
            try {
                redirect_target = csrs_.return_from_trap();
                redirect = true;
            } catch (const Error&) {
                redirect_target = csrs_.enter_trap(TrapCause::IllegalInstruction,
                    id_ex_.pc, id_ex_.instruction.raw);
                redirect = true;
                next_ex_mem.valid = false;
                ++stats_.traps;
            }
            break;
        case Opcode::Flw: case Opcode::Fld: case Opcode::Fsw: case Opcode::Fsd:
            next_ex_mem.address = lhs + imm;
            next_ex_mem.store_value = id_ex_.fp_rhs;
            break;
        case Opcode::FcvtWS: case Opcode::FcvtWUS: case Opcode::FcvtLS: case Opcode::FcvtLUS:
        case Opcode::FcvtWD: case Opcode::FcvtWUD: case Opcode::FcvtLD: case Opcode::FcvtLUD: {
            const bool single = op == Opcode::FcvtWS || op == Opcode::FcvtWUS ||
                op == Opcode::FcvtLS || op == Opcode::FcvtLUS;
            const bool unsigned_result = op == Opcode::FcvtWUS || op == Opcode::FcvtLUS ||
                op == Opcode::FcvtWUD || op == Opcode::FcvtLUD;
            const unsigned width = (op == Opcode::FcvtWS || op == Opcode::FcvtWUS ||
                op == Opcode::FcvtWD || op == Opcode::FcvtWUD) ? 32U : 64U;
            const FpResult converted = FPU::to_integer(id_ex_.fp_lhs,
                single ? FpFormat::Binary32 : FpFormat::Binary64, unsigned_result, width,
                static_cast<FpRoundingMode>(id_ex_.rounding_mode));
            result = converted.value;
            next_ex_mem.fp_flags = converted.flags;
            break;
        }
        case Opcode::FcvtSW: case Opcode::FcvtSWU: case Opcode::FcvtSL: case Opcode::FcvtSLU:
        case Opcode::FcvtDW: case Opcode::FcvtDWU: case Opcode::FcvtDL: case Opcode::FcvtDLU: {
            const bool single = op == Opcode::FcvtSW || op == Opcode::FcvtSWU ||
                op == Opcode::FcvtSL || op == Opcode::FcvtSLU;
            const bool unsigned_source = op == Opcode::FcvtSWU || op == Opcode::FcvtSLU ||
                op == Opcode::FcvtDWU || op == Opcode::FcvtDLU;
            const unsigned width = (op == Opcode::FcvtSW || op == Opcode::FcvtSWU ||
                op == Opcode::FcvtDW || op == Opcode::FcvtDWU) ? 32U : 64U;
            const FpResult converted = FPU::from_integer(lhs,
                single ? FpFormat::Binary32 : FpFormat::Binary64, unsigned_source, width,
                static_cast<FpRoundingMode>(id_ex_.rounding_mode));
            result = converted.value;
            next_ex_mem.fp_flags = converted.flags;
            break;
        }
        case Opcode::FcvtSD: case Opcode::FcvtDS: {
            const FpResult converted = FPU::convert_format(id_ex_.fp_lhs,
                op == Opcode::FcvtSD ? FpFormat::Binary64 : FpFormat::Binary32,
                op == Opcode::FcvtSD ? FpFormat::Binary32 : FpFormat::Binary64,
                static_cast<FpRoundingMode>(id_ex_.rounding_mode));
            result = converted.value;
            next_ex_mem.fp_flags = converted.flags;
            break;
        }
        case Opcode::FmvXW: result = signed_word(static_cast<u32>(id_ex_.fp_lhs)); break;
        case Opcode::FmvXD: result = id_ex_.fp_lhs; break;
        case Opcode::FmvWX: result = FPU::box_single(static_cast<u32>(lhs)); break;
        case Opcode::FmvDX: result = lhs; break;
        case Opcode::FclassS:
            result = FPU::classify(id_ex_.fp_lhs, FpFormat::Binary32);
            break;
        case Opcode::FclassD:
            result = FPU::classify(id_ex_.fp_lhs, FpFormat::Binary64);
            break;
        case Opcode::FsqrtS: case Opcode::FsqrtD: {
            const auto format = op == Opcode::FsqrtS ? FpFormat::Binary32 : FpFormat::Binary64;
            const auto value = FPU::square_root(id_ex_.fp_lhs, format,
                static_cast<FpRoundingMode>(id_ex_.rounding_mode));
            result = value.value; next_ex_mem.fp_flags = value.flags;
            break;
        }
        case Opcode::FmaddS: case Opcode::FmsubS: case Opcode::FnmsubS: case Opcode::FnmaddS: case Opcode::FmaddD: case Opcode::FmsubD: case Opcode::FnmsubD: case Opcode::FnmaddD: {
            const bool single = op == Opcode::FmaddS || op == Opcode::FmsubS ||
                op == Opcode::FnmsubS || op == Opcode::FnmaddS;
            const bool neg_product = op == Opcode::FnmsubS || op == Opcode::FnmaddS ||
                op == Opcode::FnmsubD || op == Opcode::FnmaddD;
            const bool neg_addend = op == Opcode::FmsubS || op == Opcode::FnmaddS ||
                op == Opcode::FmsubD || op == Opcode::FnmaddD;
            const auto value = FPU::fused_multiply_add(id_ex_.fp_lhs, id_ex_.fp_rhs,
                id_ex_.fp_third, single ? FpFormat::Binary32 : FpFormat::Binary64,
                static_cast<FpRoundingMode>(id_ex_.rounding_mode), neg_product, neg_addend);
            result = value.value; next_ex_mem.fp_flags = value.flags;
            break;
        }
        case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
        case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
        case Opcode::FsgnjxS: case Opcode::FeqS: case Opcode::FltS: case Opcode::FleS:
        case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD: case Opcode::FdivD:
        case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD: case Opcode::FsgnjnD:
        case Opcode::FsgnjxD: case Opcode::FeqD: case Opcode::FltD: case Opcode::FleD: {
            FpOperation fp_op = FpOperation::Add;
            switch (op) {
            case Opcode::FaddS: case Opcode::FaddD: fp_op = FpOperation::Add; break;
            case Opcode::FsubS: case Opcode::FsubD: fp_op = FpOperation::Subtract; break;
            case Opcode::FmulS: case Opcode::FmulD: fp_op = FpOperation::Multiply; break;
            case Opcode::FdivS: case Opcode::FdivD: fp_op = FpOperation::Divide; break;
            case Opcode::FminS: case Opcode::FminD: fp_op = FpOperation::Minimum; break;
            case Opcode::FmaxS: case Opcode::FmaxD: fp_op = FpOperation::Maximum; break;
            case Opcode::FsgnjS: case Opcode::FsgnjD: fp_op = FpOperation::SignInject; break;
            case Opcode::FsgnjnS: case Opcode::FsgnjnD: fp_op = FpOperation::SignInjectNegate; break;
            case Opcode::FsgnjxS: case Opcode::FsgnjxD: fp_op = FpOperation::SignInjectXor; break;
            case Opcode::FeqS: case Opcode::FeqD: fp_op = FpOperation::Equal; break;
            case Opcode::FltS: case Opcode::FltD: fp_op = FpOperation::LessThan; break;
            case Opcode::FleS: case Opcode::FleD: fp_op = FpOperation::LessEqual; break;
            default: break;
            }
            const bool single = op == Opcode::FaddS || op == Opcode::FsubS ||
                op == Opcode::FmulS || op == Opcode::FdivS || op == Opcode::FminS ||
                op == Opcode::FmaxS || op == Opcode::FsgnjS || op == Opcode::FsgnjnS ||
                op == Opcode::FsgnjxS || op == Opcode::FeqS || op == Opcode::FltS || op == Opcode::FleS;
            const FpResult fp_result = FPU::execute_with_flags(fp_op,
                id_ex_.fp_lhs, id_ex_.fp_rhs,
                single ? FpFormat::Binary32 : FpFormat::Binary64,
                static_cast<FpRoundingMode>(id_ex_.rounding_mode));
            result = fp_result.value;
            next_ex_mem.fp_flags = fp_result.flags;
            break;
        }
        case Opcode::Fence: break;
        case Opcode::Ebreak: next_ex_mem.halt = true; stop_fetch_ = true; squash_younger = true; break;
        case Opcode::Ecall:
            redirect_target = csrs_.enter_trap(
                csrs_.privilege() == PrivilegeLevel::User
                    ? TrapCause::EnvironmentCallFromUser
                    : TrapCause::EnvironmentCallFromMachine,
                id_ex_.pc, 0);
            redirect = true;
            next_ex_mem.valid = false;
            ++stats_.traps;
            break;
        case Opcode::Vsetvli: case Opcode::Vsetivli: case Opcode::Vsetvl:
        case Opcode::VaddVV: case Opcode::VsubVV: case Opcode::VmulVV:
        case Opcode::VdivuVV: case Opcode::VdivVV: case Opcode::VremuVV: case Opcode::VremVV:
        case Opcode::VandVV: case Opcode::VorVV: case Opcode::VxorVV:
        case Opcode::VaddVX: case Opcode::VsubVX: case Opcode::VmulVX:
        case Opcode::VdivuVX: case Opcode::VdivVX: case Opcode::VremuVX: case Opcode::VremVX:
        case Opcode::VandVX: case Opcode::VorVX: case Opcode::VxorVX:
        case Opcode::VaddVI: case Opcode::VrsubVI: case Opcode::VandVI:
        case Opcode::VorVI: case Opcode::VxorVI:
        case Opcode::VminuVV: case Opcode::VminVV: case Opcode::VmaxuVV: case Opcode::VmaxVV:
        case Opcode::VminuVX: case Opcode::VminVX: case Opcode::VmaxuVX: case Opcode::VmaxVX:
        case Opcode::VshiftLeftVV: case Opcode::VshiftRightVV: case Opcode::VshiftRightArithmeticVV:
        case Opcode::VshiftLeftVX: case Opcode::VshiftRightVX: case Opcode::VshiftRightArithmeticVX:
        case Opcode::VshiftLeftVI: case Opcode::VshiftRightVI: case Opcode::VshiftRightArithmeticVI:
        case Opcode::VcpopM: case Opcode::VfirstM:
        case Opcode::VrgatherVV: case Opcode::VrgatherVX: case Opcode::VrgatherVI:
        case Opcode::VslideUpVX: case Opcode::VslideDownVX: case Opcode::VslideUpVI: case Opcode::VslideDownVI:
        case Opcode::Vslide1UpVX: case Opcode::Vslide1DownVX: case Opcode::VcompressVM:
        case Opcode::VmsbfM: case Opcode::VmsofM: case Opcode::VmsifM:
        case Opcode::ViotaM: case Opcode::VidV:
        case Opcode::VmandnotMM: case Opcode::VmandMM: case Opcode::VmorMM: case Opcode::VmxorMM:
        case Opcode::VmornotMM: case Opcode::VmnandMM: case Opcode::VmnorMM: case Opcode::VmxnorMM:
        case Opcode::VredsumVS: case Opcode::VredandVS: case Opcode::VredorVS: case Opcode::VredxorVS:
        case Opcode::VredminuVS: case Opcode::VredminVS: case Opcode::VredmaxuVS: case Opcode::VredmaxVS:
        case Opcode::VmseqVV: case Opcode::VmsneVV: case Opcode::VmsltuVV: case Opcode::VmsltVV:
        case Opcode::VmsleuVV: case Opcode::VmsleVV: case Opcode::VmsgtuVV: case Opcode::VmsgtVV:
        case Opcode::VmseqVX: case Opcode::VmsneVX: case Opcode::VmsltuVX: case Opcode::VmsltVX:
        case Opcode::VmsleuVX: case Opcode::VmsleVX: case Opcode::VmsgtuVX: case Opcode::VmsgtVX:
        case Opcode::VmseqVI: case Opcode::VmsneVI: case Opcode::VmsleuVI: case Opcode::VmsleVI:
        case Opcode::VmsgtuVI: case Opcode::VmsgtVI: {
            const Instruction& ins = id_ex_.instruction;
            const u64 a = lhs;
            const u64 b = rhs_reg;
            try {
                switch (op) {
                            case Opcode::Vsetvli:
                            case Opcode::Vsetvl: {
                                const u64 avl = ins.rs1 == 0
                                    ? (ins.rd == 0 ? vector_unit_.vl() : std::numeric_limits<u64>::max())
                                    : a;
                                const u16 type = ins.opcode == Opcode::Vsetvl
                                    ? static_cast<u16>(b) : static_cast<u16>(ins.immediate);
                                result = vector_unit_.configure(avl, type);
                                
                                break;
                            }
                            case Opcode::Vsetivli:
                                result = vector_unit_.configure(ins.rs1, static_cast<u16>(ins.immediate));
                                
                                break;
                            case Opcode::VaddVV: case Opcode::VsubVV: case Opcode::VmulVV:
                            case Opcode::VdivuVV: case Opcode::VdivVV: case Opcode::VremuVV: case Opcode::VremVV:
                            case Opcode::VandVV: case Opcode::VorVV: case Opcode::VxorVV:
                            case Opcode::VaddVX: case Opcode::VsubVX: case Opcode::VmulVX:
                            case Opcode::VdivuVX: case Opcode::VdivVX: case Opcode::VremuVX: case Opcode::VremVX:
                            case Opcode::VandVX: case Opcode::VorVX: case Opcode::VxorVX:
                            case Opcode::VaddVI: case Opcode::VrsubVI: case Opcode::VandVI:
                            case Opcode::VorVI: case Opcode::VxorVI:
                            case Opcode::VminuVV: case Opcode::VminVV: case Opcode::VmaxuVV: case Opcode::VmaxVV:
                            case Opcode::VminuVX: case Opcode::VminVX: case Opcode::VmaxuVX: case Opcode::VmaxVX:
                            case Opcode::VshiftLeftVV: case Opcode::VshiftRightVV: case Opcode::VshiftRightArithmeticVV:
                            case Opcode::VshiftLeftVX: case Opcode::VshiftRightVX: case Opcode::VshiftRightArithmeticVX:
                            case Opcode::VshiftLeftVI: case Opcode::VshiftRightVI: case Opcode::VshiftRightArithmeticVI: {
                                using Op = RVVUnit::Operation;
                                Op operation = Op::Add;
                                switch (ins.opcode) {
                                case Opcode::VsubVV: case Opcode::VsubVX: operation = Op::Subtract; break;
                                case Opcode::VmulVV: case Opcode::VmulVX: operation = Op::Multiply; break;
                                case Opcode::VdivuVV: case Opcode::VdivuVX: operation = Op::DivideUnsigned; break;
                                case Opcode::VdivVV: case Opcode::VdivVX: operation = Op::DivideSigned; break;
                                case Opcode::VremuVV: case Opcode::VremuVX: operation = Op::RemainderUnsigned; break;
                                case Opcode::VremVV: case Opcode::VremVX: operation = Op::RemainderSigned; break;
                                case Opcode::VandVV: case Opcode::VandVX: case Opcode::VandVI: operation = Op::BitAnd; break;
                                case Opcode::VorVV: case Opcode::VorVX: case Opcode::VorVI: operation = Op::BitOr; break;
                                case Opcode::VxorVV: case Opcode::VxorVX: case Opcode::VxorVI: operation = Op::BitXor; break;
                                case Opcode::VrsubVI: operation = Op::ReverseSubtract; break;
                                case Opcode::VminuVV: case Opcode::VminuVX: operation = Op::MinUnsigned; break;
                                case Opcode::VminVV: case Opcode::VminVX: operation = Op::MinSigned; break;
                                case Opcode::VmaxuVV: case Opcode::VmaxuVX: operation = Op::MaxUnsigned; break;
                                case Opcode::VmaxVV: case Opcode::VmaxVX: operation = Op::MaxSigned; break;
                                case Opcode::VshiftLeftVV: case Opcode::VshiftLeftVX: case Opcode::VshiftLeftVI: operation = Op::ShiftLeft; break;
                                case Opcode::VshiftRightVV: case Opcode::VshiftRightVX: case Opcode::VshiftRightVI: operation = Op::ShiftRightLogical; break;
                                case Opcode::VshiftRightArithmeticVV: case Opcode::VshiftRightArithmeticVX:
                                case Opcode::VshiftRightArithmeticVI: operation = Op::ShiftRightArithmetic; break;
                                default: break;
                                }
                                const bool vx = ins.opcode == Opcode::VaddVX || ins.opcode == Opcode::VsubVX ||
                                    ins.opcode == Opcode::VmulVX || ins.opcode == Opcode::VdivuVX ||
                                    ins.opcode == Opcode::VdivVX || ins.opcode == Opcode::VremuVX ||
                                    ins.opcode == Opcode::VremVX || ins.opcode == Opcode::VandVX ||
                                    ins.opcode == Opcode::VorVX || ins.opcode == Opcode::VxorVX ||
                                    ins.opcode == Opcode::VminuVX || ins.opcode == Opcode::VminVX ||
                                    ins.opcode == Opcode::VmaxuVX || ins.opcode == Opcode::VmaxVX ||
                                    ins.opcode == Opcode::VshiftLeftVX || ins.opcode == Opcode::VshiftRightVX ||
                                    ins.opcode == Opcode::VshiftRightArithmeticVX;
                                const bool vi = ins.opcode == Opcode::VaddVI || ins.opcode == Opcode::VrsubVI ||
                                    ins.opcode == Opcode::VandVI || ins.opcode == Opcode::VorVI ||
                                    ins.opcode == Opcode::VxorVI || ins.opcode == Opcode::VshiftLeftVI ||
                                    ins.opcode == Opcode::VshiftRightVI || ins.opcode == Opcode::VshiftRightArithmeticVI;
                                if (vx) vector_unit_.execute_scalar(operation, ins.rd, ins.rs2,
                                    a, ((ins.raw >> 25U) & 1U) != 0);
                                else if (vi) {
                                    i32 immediate = static_cast<i32>(ins.rs1 & 0x1FU);
                                    if ((immediate & 0x10) != 0) immediate |= ~0x1F;
                                    vector_unit_.execute_scalar(operation, ins.rd, ins.rs2,
                                        static_cast<u64>(static_cast<i64>(immediate)), ((ins.raw >> 25U) & 1U) != 0);
                                } else vector_unit_.execute(operation, ins.rd, ins.rs1, ins.rs2,
                                    ((ins.raw >> 25U) & 1U) != 0);
                                break;
                            }
                            case Opcode::VrgatherVV: case Opcode::VrgatherVX: case Opcode::VrgatherVI:
                            case Opcode::VslideUpVX: case Opcode::VslideDownVX:
                            case Opcode::VslideUpVI: case Opcode::VslideDownVI:
                            case Opcode::Vslide1UpVX: case Opcode::Vslide1DownVX: {
                                using Permute = RVVUnit::Permutation;
                                Permute operation = Permute::GatherVV;
                                switch (ins.opcode) {
                                case Opcode::VrgatherVX: operation = Permute::GatherVX; break;
                                case Opcode::VrgatherVI: operation = Permute::GatherVI; break;
                                case Opcode::VslideUpVX: operation = Permute::SlideUpVX; break;
                                case Opcode::VslideDownVX: operation = Permute::SlideDownVX; break;
                                case Opcode::VslideUpVI: operation = Permute::SlideUpVI; break;
                                case Opcode::VslideDownVI: operation = Permute::SlideDownVI; break;
                                case Opcode::Vslide1UpVX: operation = Permute::Slide1UpVX; break;
                                case Opcode::Vslide1DownVX: operation = Permute::Slide1DownVX; break;
                                default: break;
                                }
                                const bool immediate = ins.opcode == Opcode::VrgatherVI ||
                                    ins.opcode == Opcode::VslideUpVI || ins.opcode == Opcode::VslideDownVI;
                                const u64 scalar = immediate ? static_cast<u64>(ins.rs1 & 0x1FU) : a;
                                vector_unit_.execute_permute(operation, ins.rd, ins.rs2, ins.rs1, scalar,
                                    ((ins.raw >> 25U) & 1U) != 0);
                                break;
                            }
                            case Opcode::VcompressVM:
                                vector_unit_.execute_compress(ins.rd, ins.rs2, ins.rs1,
                                    ((ins.raw >> 25U) & 1U) != 0);
                                break;
                            case Opcode::VmsbfM: case Opcode::VmsofM: case Opcode::VmsifM: {
                                using Prefix = RVVUnit::MaskPrefix;
                                const Prefix operation = ins.opcode == Opcode::VmsbfM ? Prefix::BeforeFirst :
                                    ins.opcode == Opcode::VmsofM ? Prefix::OnlyFirst : Prefix::ThroughFirst;
                                vector_unit_.execute_mask_prefix(operation, ins.rd, ins.rs2,
                                    ((ins.raw >> 25U) & 1U) != 0);
                                break;
                            }
                            case Opcode::ViotaM:
                                vector_unit_.execute_iota(ins.rd, ins.rs2, ((ins.raw >> 25U) & 1U) != 0);
                                break;
                            case Opcode::VidV:
                                vector_unit_.execute_vid(ins.rd, ((ins.raw >> 25U) & 1U) != 0);
                                break;
                            case Opcode::VmandnotMM: case Opcode::VmandMM: case Opcode::VmorMM: case Opcode::VmxorMM:
                            case Opcode::VmornotMM: case Opcode::VmnandMM: case Opcode::VmnorMM: case Opcode::VmxnorMM: {
                                using MaskOperation = RVVUnit::MaskOperation;
                                MaskOperation operation = MaskOperation::And;
                                switch (ins.opcode) {
                                case Opcode::VmandnotMM: operation = MaskOperation::AndNot; break;
                                case Opcode::VmorMM: operation = MaskOperation::Or; break;
                                case Opcode::VmxorMM: operation = MaskOperation::Xor; break;
                                case Opcode::VmornotMM: operation = MaskOperation::OrNot; break;
                                case Opcode::VmnandMM: operation = MaskOperation::Nand; break;
                                case Opcode::VmnorMM: operation = MaskOperation::Nor; break;
                                case Opcode::VmxnorMM: operation = MaskOperation::Xnor; break;
                                default: break;
                                }
                                vector_unit_.execute_mask_logical(operation, ins.rd, ins.rs1, ins.rs2);
                                break;
                            }
                            case Opcode::VcpopM: case Opcode::VfirstM:
                                result = vector_unit_.count_mask(ins.rs2, ins.opcode == Opcode::VfirstM,
                                    ((ins.raw >> 25U) & 1U) != 0);
                                
                                break;
                            case Opcode::VredsumVS: case Opcode::VredandVS: case Opcode::VredorVS:
                            case Opcode::VredxorVS: case Opcode::VredminuVS: case Opcode::VredminVS:
                            case Opcode::VredmaxuVS: case Opcode::VredmaxVS: {
                                using Reduction = RVVUnit::Reduction;
                                Reduction operation = Reduction::Sum;
                                switch (ins.opcode) {
                                case Opcode::VredandVS: operation = Reduction::And; break;
                                case Opcode::VredorVS: operation = Reduction::Or; break;
                                case Opcode::VredxorVS: operation = Reduction::Xor; break;
                                case Opcode::VredminuVS: operation = Reduction::MinUnsigned; break;
                                case Opcode::VredminVS: operation = Reduction::MinSigned; break;
                                case Opcode::VredmaxuVS: operation = Reduction::MaxUnsigned; break;
                                case Opcode::VredmaxVS: operation = Reduction::MaxSigned; break;
                                default: break;
                                }
                                vector_unit_.execute_reduce(operation, ins.rd, ins.rs1, ins.rs2,
                                    ((ins.raw >> 25U) & 1U) != 0);
                                break;
                            }
                            case Opcode::VmseqVV: case Opcode::VmsneVV: case Opcode::VmsltuVV:
                            case Opcode::VmsltVV: case Opcode::VmsleuVV: case Opcode::VmsleVV:
                            case Opcode::VmsgtuVV: case Opcode::VmsgtVV:
                            case Opcode::VmseqVX: case Opcode::VmsneVX: case Opcode::VmsltuVX:
                            case Opcode::VmsltVX: case Opcode::VmsleuVX: case Opcode::VmsleVX:
                            case Opcode::VmsgtuVX: case Opcode::VmsgtVX:
                            case Opcode::VmseqVI: case Opcode::VmsneVI: case Opcode::VmsleuVI:
                            case Opcode::VmsleVI: case Opcode::VmsgtuVI: case Opcode::VmsgtVI: {
                                using Compare = RVVUnit::Compare;
                                Compare operation = Compare::Equal;
                                switch (ins.opcode) {
                                case Opcode::VmsneVV: case Opcode::VmsneVX: case Opcode::VmsneVI:
                                    operation = Compare::NotEqual; break;
                                case Opcode::VmsltuVV: case Opcode::VmsltuVX:
                                    operation = Compare::LessUnsigned; break;
                                case Opcode::VmsltVV: case Opcode::VmsltVX:
                                    operation = Compare::LessSigned; break;
                                case Opcode::VmsleuVV: case Opcode::VmsleuVX: case Opcode::VmsleuVI:
                                    operation = Compare::LessEqualUnsigned; break;
                                case Opcode::VmsleVV: case Opcode::VmsleVX: case Opcode::VmsleVI:
                                    operation = Compare::LessEqualSigned; break;
                                case Opcode::VmsgtuVV: case Opcode::VmsgtuVX: case Opcode::VmsgtuVI:
                                    operation = Compare::GreaterUnsigned; break;
                                case Opcode::VmsgtVV: case Opcode::VmsgtVX: case Opcode::VmsgtVI:
                                    operation = Compare::GreaterSigned; break;
                                default: break;
                                }
                                const bool vx = ins.opcode == Opcode::VmseqVX || ins.opcode == Opcode::VmsneVX ||
                                    ins.opcode == Opcode::VmsltuVX || ins.opcode == Opcode::VmsltVX ||
                                    ins.opcode == Opcode::VmsleuVX || ins.opcode == Opcode::VmsleVX ||
                                    ins.opcode == Opcode::VmsgtuVX || ins.opcode == Opcode::VmsgtVX;
                                const bool vi = ins.opcode == Opcode::VmseqVI || ins.opcode == Opcode::VmsneVI ||
                                    ins.opcode == Opcode::VmsleuVI || ins.opcode == Opcode::VmsleVI ||
                                    ins.opcode == Opcode::VmsgtuVI || ins.opcode == Opcode::VmsgtVI;
                                const bool unmasked = ((ins.raw >> 25U) & 1U) != 0;
                                if (vx) {
                                    vector_unit_.execute_compare_scalar(operation, ins.rd, ins.rs2, a, unmasked);
                                } else if (vi) {
                                    i32 immediate = static_cast<i32>(ins.rs1 & 0x1FU);
                                    if ((immediate & 0x10) != 0) immediate |= ~0x1F;
                                    vector_unit_.execute_compare_scalar(operation, ins.rd, ins.rs2,
                                        static_cast<u64>(static_cast<i64>(immediate)), unmasked);
                                } else {
                                    vector_unit_.execute_compare(operation, ins.rd, ins.rs2, ins.rs1, unmasked);
                                }
                                break;
                            }
                    
                }
            } catch (const Error&) {
                redirect_target = csrs_.enter_trap(
                    TrapCause::IllegalInstruction, id_ex_.pc, id_ex_.instruction.raw);
                redirect = true;
                next_ex_mem.valid = false;
                ++stats_.traps;
            }
            break;
        }
        case Opcode::Vle8:
        case Opcode::Vle16:
        case Opcode::Vle32:
        case Opcode::Vle64:
        case Opcode::Vle8Strided:
        case Opcode::Vle16Strided:
        case Opcode::Vle32Strided:
        case Opcode::Vle64Strided:
        case Opcode::Vse8:
        case Opcode::Vse16:
        case Opcode::Vse32:
        case Opcode::Vse64:
        case Opcode::Vse8Strided:
        case Opcode::Vse16Strided:
        case Opcode::Vse32Strided:
        case Opcode::Vse64Strided:
        case Opcode::Vle8IndexedUnordered:
        case Opcode::Vle16IndexedUnordered:
        case Opcode::Vle32IndexedUnordered:
        case Opcode::Vle64IndexedUnordered:
        case Opcode::Vle8IndexedOrdered:
        case Opcode::Vle16IndexedOrdered:
        case Opcode::Vle32IndexedOrdered:
        case Opcode::Vle64IndexedOrdered:
        case Opcode::Vse8IndexedUnordered:
        case Opcode::Vse16IndexedUnordered:
        case Opcode::Vse32IndexedUnordered:
        case Opcode::Vse64IndexedUnordered:
        case Opcode::Vse8IndexedOrdered:
        case Opcode::Vse16IndexedOrdered:
        case Opcode::Vse32IndexedOrdered:
        case Opcode::Vse64IndexedOrdered:
        case Opcode::VleMask:
        case Opcode::VseMask:
        case Opcode::VleWhole:
        case Opcode::VseWhole:
        case Opcode::Vle8FF:
        case Opcode::Vle16FF:
        case Opcode::Vle32FF:
        case Opcode::Vle64FF:
            next_ex_mem.address = lhs;
            next_ex_mem.store_value = rhs_reg;
            break;
        case Opcode::Invalid: throw DecodeError("Invalid instruction in pipeline");
        }
        next_ex_mem.result = result;
        next_ex_mem.writes_rd = writes_register(op) ||
            op == Opcode::Vsetvli || op == Opcode::Vsetivli || op == Opcode::Vsetvl ||
            op == Opcode::VcpopM || op == Opcode::VfirstM ||
            op == Opcode::FeqS || op == Opcode::FltS || op == Opcode::FleS ||
            op == Opcode::FeqD || op == Opcode::FltD || op == Opcode::FleD;
        next_ex_mem.writes_fp = writes_fp_register(op);
        next_ex_mem.is_load = is_load(op);
        next_ex_mem.is_store = is_store(op);
        if (redirect) {
            if (trace_ != nullptr) {
                trace_->record({stats_.cycles, "cpu", "control_redirect",
                    std::numeric_limits<u32>::max(), std::numeric_limits<u32>::max(),
                    id_ex_.pc, redirect_target,
                    op == Opcode::Jal || op == Opcode::Jalr ? 1U : 0U});
            }
            if ((redirect_target & 1U) != 0) {
                redirect_target = csrs_.enter_trap(
                    TrapCause::InstructionAddressMisaligned, id_ex_.pc, redirect_target);
                next_ex_mem.valid = false;
                ++stats_.traps;
            }
            ++stats_.control_flushes;
        }
    }

    // ID: detect the classic load-use dependency; one bubble is inserted.
    bool stall = false;
    if (if_id_.valid && id_ex_.valid && is_load(id_ex_.instruction.opcode) &&
        id_ex_.instruction.rd != 0 && id_ex_.instruction.opcode != Opcode::Flw &&
        id_ex_.instruction.opcode != Opcode::Fld) {
        const auto op = decoder_.decode(if_id_.instruction.raw).opcode;
        const Instruction consumer = decoder_.decode(if_id_.instruction.raw);
        stall = (uses_rs1(op) && consumer.rs1 == id_ex_.instruction.rd) ||
                (uses_rs2(op) && consumer.rs2 == id_ex_.instruction.rd);
    }
    if (if_id_.valid && !stall) {
        const Instruction consumer = decoder_.decode(if_id_.instruction.raw);
        const auto pending_fp_write = [](const Latch& latch) {
            return latch.valid && PipelineCPU::writes_fp_register(latch.instruction.opcode);
        };
        const bool reads_fp1 = uses_fp_rs1(consumer.opcode);
        const bool reads_fp2 = uses_fp_rs2(consumer.opcode);
        const bool reads_fp3 = consumer.opcode == Opcode::FmaddS || consumer.opcode == Opcode::FmsubS ||
            consumer.opcode == Opcode::FnmsubS || consumer.opcode == Opcode::FnmaddS ||
            consumer.opcode == Opcode::FmaddD || consumer.opcode == Opcode::FmsubD ||
            consumer.opcode == Opcode::FnmsubD || consumer.opcode == Opcode::FnmaddD;
        const u8 rs3 = static_cast<u8>(consumer.raw >> 27U);
        const bool dep_id = pending_fp_write(id_ex_) &&
            ((reads_fp1 && consumer.rs1 == id_ex_.instruction.rd) ||
             (reads_fp2 && consumer.rs2 == id_ex_.instruction.rd) ||
             (reads_fp3 && rs3 == id_ex_.instruction.rd));
        const bool dep_ex = pending_fp_write(ex_mem_) &&
            ((reads_fp1 && consumer.rs1 == ex_mem_.instruction.rd) ||
             (reads_fp2 && consumer.rs2 == ex_mem_.instruction.rd) ||
             (reads_fp3 && rs3 == ex_mem_.instruction.rd));
        stall = dep_id || dep_ex;
    }

    if (redirect || squash_younger) {
        // Both younger instructions are discarded on a taken control transfer or halt.
        if (redirect) fetch_pc_ = redirect_target;
        next_if_id = {};
        next_id_ex = {};
    } else if (stall) {
        ++stats_.data_stalls;
        next_id_ex = {};
        next_if_id = if_id_;
    } else {
        bool trapped_in_decode = false;
        if (if_id_.valid) {
            if (if_id_.fault) {
                fetch_pc_ = csrs_.enter_trap(
                    if_id_.fault_cause, if_id_.pc, if_id_.fault_value);
                ++stats_.traps;
                trapped_in_decode = true;
            } else {
                const Instruction ins = decoder_.decode(if_id_.instruction.raw);
                const bool fp_rounding = ins.opcode == Opcode::FsqrtS || ins.opcode == Opcode::FsqrtD ||
                    ins.opcode == Opcode::FmaddS || ins.opcode == Opcode::FmsubS ||
                    ins.opcode == Opcode::FnmsubS || ins.opcode == Opcode::FnmaddS ||
                    ins.opcode == Opcode::FmaddD || ins.opcode == Opcode::FmsubD ||
                    ins.opcode == Opcode::FnmsubD || ins.opcode == Opcode::FnmaddD ||
                    ins.opcode == Opcode::FaddS || ins.opcode == Opcode::FsubS ||
                    ins.opcode == Opcode::FmulS || ins.opcode == Opcode::FdivS ||
                    ins.opcode == Opcode::FaddD || ins.opcode == Opcode::FsubD ||
                    ins.opcode == Opcode::FmulD || ins.opcode == Opcode::FdivD ||
                    ins.opcode == Opcode::FcvtWS || ins.opcode == Opcode::FcvtWUS ||
                    ins.opcode == Opcode::FcvtLS || ins.opcode == Opcode::FcvtLUS ||
                    ins.opcode == Opcode::FcvtWD || ins.opcode == Opcode::FcvtWUD ||
                    ins.opcode == Opcode::FcvtLD || ins.opcode == Opcode::FcvtLUD ||
                    ins.opcode == Opcode::FcvtSW || ins.opcode == Opcode::FcvtSWU ||
                    ins.opcode == Opcode::FcvtSL || ins.opcode == Opcode::FcvtSLU ||
                    ins.opcode == Opcode::FcvtDW || ins.opcode == Opcode::FcvtDWU ||
                    ins.opcode == Opcode::FcvtDL || ins.opcode == Opcode::FcvtDLU ||
                    ins.opcode == Opcode::FcvtSD || ins.opcode == Opcode::FcvtDS;
                const u8 effective_rm = ins.funct3 == 7U
                    ? static_cast<u8>(csrs_.read(CSRFile::FRM)) : ins.funct3;
                if (!ins.valid() || (is_rvv_opcode(ins.opcode) && !is_pipeline_rvv_integer_opcode(ins.opcode)) ||
                    (fp_rounding && effective_rm > 4U)) {
                    fetch_pc_ = csrs_.enter_trap(
                        TrapCause::IllegalInstruction, if_id_.pc, if_id_.instruction.raw);
                    ++stats_.traps;
                    trapped_in_decode = true;
                } else {
                    next_id_ex.valid = true;
                    next_id_ex.instruction = ins;
                    next_id_ex.pc = if_id_.pc;
                    next_id_ex.instruction_length = if_id_.instruction_length;
                    next_id_ex.predicted_next_pc = if_id_.predicted_next_pc;
                    next_id_ex.lhs = registers_.read(ins.rs1);
                    next_id_ex.rhs = registers_.read(ins.rs2);
                    next_id_ex.store_value = next_id_ex.rhs;
                    next_id_ex.fp_lhs = fp_registers_[ins.rs1];
                    next_id_ex.fp_rhs = fp_registers_[ins.rs2];
                    next_id_ex.fp_third = fp_registers_[static_cast<u8>(ins.raw >> 27U)];
                    next_id_ex.rounding_mode = fp_rounding ? effective_rm : 0;
                }
            }
        }
        if (!trapped_in_decode && !halted_ && !stop_fetch_) {
            next_if_id.valid = true;
            next_if_id.pc = fetch_pc_;
            if ((fetch_pc_ & 1U) != 0) {
                next_if_id.fault = true;
                next_if_id.fault_cause = TrapCause::InstructionAddressMisaligned;
                next_if_id.fault_value = fetch_pc_;
            } else {
                try {
                    const u16 first_half = memory_.read16(fetch_pc_);
                    if ((first_half & 3U) != 3U) {
                        const auto expanded = RV64CDecompressor::decompress(first_half);
                        if (!expanded) {
                            next_if_id.fault = true;
                            next_if_id.fault_cause = TrapCause::IllegalInstruction;
                            next_if_id.fault_value = first_half;
                        } else {
                            next_if_id.instruction.raw = *expanded;
                            next_if_id.instruction_length = 2;
                        }
                    } else if (!RV64CDecompressor::is_32bit_prefix(first_half)) {
                        next_if_id.fault = true;
                        next_if_id.fault_cause = TrapCause::IllegalInstruction;
                        // mtval reports the low 32 bits of the unsupported
                        // instruction-length prefix when the bytes are readable.
                        next_if_id.fault_value = memory_.read32(fetch_pc_);
                    } else {
                        next_if_id.instruction.raw = memory_.read32(fetch_pc_);
                        next_if_id.instruction_length = 4;
                    }
                } catch (const Error& error) {
                    if (error.code() != ErrorCode::OutOfBounds &&
                        error.code() != ErrorCode::MemoryAccessViolation) throw;
                    next_if_id.fault = true;
                    next_if_id.fault_cause = TrapCause::InstructionAccessFault;
                    next_if_id.fault_value = fetch_pc_;
                }
            }
            if (!next_if_id.fault) {
                next_if_id.predicted_next_pc = fetch_pc_ + next_if_id.instruction_length;
                const Instruction fetched = decoder_.decode(next_if_id.instruction.raw);
                const Opcode fetched_op = fetched.opcode;
                const bool conditional = fetched_op == Opcode::Beq || fetched_op == Opcode::Bne ||
                    fetched_op == Opcode::Blt || fetched_op == Opcode::Bge ||
                    fetched_op == Opcode::Bltu || fetched_op == Opcode::Bgeu;
                if (conditional || fetched_op == Opcode::Jalr) {
                    const BranchPrediction prediction = predictor_.predict(fetch_pc_);
                    if (prediction.taken && prediction.target_valid) {
                        next_if_id.predicted_next_pc = prediction.target;
                        fetch_pc_ = prediction.target;
                    } else fetch_pc_ += next_if_id.instruction_length;
                } else if (fetched_op == Opcode::Jal) {
                    next_if_id.predicted_next_pc = fetch_pc_ + immediate_bits(fetched.immediate);
                    fetch_pc_ = next_if_id.predicted_next_pc;
                } else fetch_pc_ += next_if_id.instruction_length;
            }
        }
    }

    mem_wb_ = next_mem_wb;
    ex_mem_ = next_ex_mem;
    id_ex_ = next_id_ex;
    if_id_ = next_if_id;
}

void PipelineCPU::run(cycle_t max_cycles) {
    cycle_t elapsed = 0;
    while ((!halted_ || !drained()) && (max_cycles == 0 || elapsed < max_cycles)) {
        tick();
        ++elapsed;
    }
    if (max_cycles != 0 && (!halted_ || !drained()))
        throw Error(ErrorCode::SimulationError, "Pipeline cycle limit reached before completion");
}

} // namespace rvlabs::cpu
