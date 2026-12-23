#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/cpu/decoder.hpp"
#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/cpu/rv64c.hpp"
#include "rvlabs/common/errors.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace rvlabs::cpu {

namespace {
bool is_vector_load_opcode(Opcode op) noexcept { switch (op) {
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
 return true; default: return false; } }
bool is_vector_store_opcode(Opcode op) noexcept { switch (op) {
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
 return true; default: return false; } }
bool is_vector_indexed_load(Opcode op) noexcept { switch (op) {
        case Opcode::Vle8IndexedUnordered:
        case Opcode::Vle16IndexedUnordered:
        case Opcode::Vle32IndexedUnordered:
        case Opcode::Vle64IndexedUnordered:
        case Opcode::Vle8IndexedOrdered:
        case Opcode::Vle16IndexedOrdered:
        case Opcode::Vle32IndexedOrdered:
        case Opcode::Vle64IndexedOrdered:
 return true; default: return false; } }
bool is_vector_indexed_store(Opcode op) noexcept { switch (op) {
        case Opcode::Vse8IndexedUnordered:
        case Opcode::Vse16IndexedUnordered:
        case Opcode::Vse32IndexedUnordered:
        case Opcode::Vse64IndexedUnordered:
        case Opcode::Vse8IndexedOrdered:
        case Opcode::Vse16IndexedOrdered:
        case Opcode::Vse32IndexedOrdered:
        case Opcode::Vse64IndexedOrdered:
 return true; default: return false; } }
bool is_vector_memory_opcode(Opcode op) noexcept {
 return is_vector_load_opcode(op) || is_vector_store_opcode(op);
}
bool is_vector_csr(u16 a) noexcept {
 return a == RVVUnit::VSTART || a == RVVUnit::VXSAT || a == RVVUnit::VXRM ||
 a == RVVUnit::VCSR || a == RVVUnit::VL || a == RVVUnit::VTYPE || a == RVVUnit::VLENB;
}
bool is_csr_opcode(OoOpcode op) noexcept {
 return op == OoOpcode::CsrReadWrite || op == OoOpcode::CsrReadSet ||
 op == OoOpcode::CsrReadClear || op == OoOpcode::CsrReadWriteImmediate ||
 op == OoOpcode::CsrReadSetImmediate || op == OoOpcode::CsrReadClearImmediate;
}
u64 execute_rvv_instruction(RVVUnit& vector_unit, const Instruction& ins, u64 a, u64 b,
 memory::Memory* memory, memory::CoherentMemory* coherent, std::size_t core_id,
 address_t& fault_address) {
 if (is_vector_memory_opcode(ins.opcode) && memory == nullptr)
  throw Error(ErrorCode::InvalidConfiguration, "OoO vector memory instruction has no memory");
 u64 result = 0;
 switch (ins.opcode) {
        case Opcode::Vsetvli:
        case Opcode::Vsetvl: {
            const u64 avl = ins.rs1 == 0
                ? (ins.rd == 0 ? vector_unit.vl() : std::numeric_limits<u64>::max())
                : a;
            const u16 type = ins.opcode == Opcode::Vsetvl
                ? static_cast<u16>(b) : static_cast<u16>(ins.immediate);
            result = vector_unit.configure(avl, type);

            break;
        }
        case Opcode::Vsetivli:
            result = vector_unit.configure(ins.rs1, static_cast<u16>(ins.immediate));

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
            if (vx) vector_unit.execute_scalar(operation, ins.rd, ins.rs2,
                a, ((ins.raw >> 25U) & 1U) != 0);
            else if (vi) {
                i32 immediate = static_cast<i32>(ins.rs1 & 0x1FU);
                if ((immediate & 0x10) != 0) immediate |= ~0x1F;
                vector_unit.execute_scalar(operation, ins.rd, ins.rs2,
                    static_cast<u64>(static_cast<i64>(immediate)), ((ins.raw >> 25U) & 1U) != 0);
            } else vector_unit.execute(operation, ins.rd, ins.rs1, ins.rs2,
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
            vector_unit.execute_permute(operation, ins.rd, ins.rs2, ins.rs1, scalar,
                ((ins.raw >> 25U) & 1U) != 0);
            break;
        }
        case Opcode::VcompressVM:
            vector_unit.execute_compress(ins.rd, ins.rs2, ins.rs1,
                ((ins.raw >> 25U) & 1U) != 0);
            break;
        case Opcode::VmsbfM: case Opcode::VmsofM: case Opcode::VmsifM: {
            using Prefix = RVVUnit::MaskPrefix;
            const Prefix operation = ins.opcode == Opcode::VmsbfM ? Prefix::BeforeFirst :
                ins.opcode == Opcode::VmsofM ? Prefix::OnlyFirst : Prefix::ThroughFirst;
            vector_unit.execute_mask_prefix(operation, ins.rd, ins.rs2,
                ((ins.raw >> 25U) & 1U) != 0);
            break;
        }
        case Opcode::ViotaM:
            vector_unit.execute_iota(ins.rd, ins.rs2, ((ins.raw >> 25U) & 1U) != 0);
            break;
        case Opcode::VidV:
            vector_unit.execute_vid(ins.rd, ((ins.raw >> 25U) & 1U) != 0);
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
            vector_unit.execute_mask_logical(operation, ins.rd, ins.rs1, ins.rs2);
            break;
        }
        case Opcode::VcpopM: case Opcode::VfirstM:
            result = vector_unit.count_mask(ins.rs2, ins.opcode == Opcode::VfirstM,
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
            vector_unit.execute_reduce(operation, ins.rd, ins.rs1, ins.rs2,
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
                vector_unit.execute_compare_scalar(operation, ins.rd, ins.rs2, a, unmasked);
            } else if (vi) {
                i32 immediate = static_cast<i32>(ins.rs1 & 0x1FU);
                if ((immediate & 0x10) != 0) immediate |= ~0x1F;
                vector_unit.execute_compare_scalar(operation, ins.rd, ins.rs2,
                    static_cast<u64>(static_cast<i64>(immediate)), unmasked);
            } else {
                vector_unit.execute_compare(operation, ins.rd, ins.rs2, ins.rs1, unmasked);
            }
            break;
        }
        case Opcode::Vle8: case Opcode::Vle16: case Opcode::Vle32: case Opcode::Vle64:
        case Opcode::Vle8Strided: case Opcode::Vle16Strided:
        case Opcode::Vle32Strided: case Opcode::Vle64Strided:
        case Opcode::Vse8: case Opcode::Vse16: case Opcode::Vse32: case Opcode::Vse64:
        case Opcode::Vse8Strided: case Opcode::Vse16Strided:
        case Opcode::Vse32Strided: case Opcode::Vse64Strided:
        case Opcode::Vle8IndexedUnordered: case Opcode::Vle16IndexedUnordered:
        case Opcode::Vle32IndexedUnordered: case Opcode::Vle64IndexedUnordered:
        case Opcode::Vle8IndexedOrdered: case Opcode::Vle16IndexedOrdered:
        case Opcode::Vle32IndexedOrdered: case Opcode::Vle64IndexedOrdered:
        case Opcode::Vse8IndexedUnordered: case Opcode::Vse16IndexedUnordered:
        case Opcode::Vse32IndexedUnordered: case Opcode::Vse64IndexedUnordered:
        case Opcode::Vse8IndexedOrdered: case Opcode::Vse16IndexedOrdered:
        case Opcode::Vse32IndexedOrdered: case Opcode::Vse64IndexedOrdered:
        case Opcode::VleMask: case Opcode::VseMask: case Opcode::VleWhole: case Opcode::VseWhole:
        case Opcode::Vle8FF: case Opcode::Vle16FF: case Opcode::Vle32FF: case Opcode::Vle64FF: {
            const bool store = is_vector_store_opcode(ins.opcode);
            const bool indexed = is_vector_indexed_load(ins.opcode) || is_vector_indexed_store(ins.opcode);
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
            const std::size_t data_width = indexed ? vector_unit.element_bytes() : encoded_width;
            const i64 stride = strided ? std::bit_cast<i64>(b) : static_cast<i64>(data_width);
            if (whole || mask_memory) {
                if (mask_memory) {
                    if (!store) vector_unit.load_mask(ins.rd, a,
                        [&](address_t address) -> u8 {
                            fault_address = address;
                            return coherent ? coherent->read8(core_id, address) : memory->read8(address);
                        });
                    else vector_unit.store_mask(ins.rd, a,
                        [&](address_t address, u8 value) {
                            fault_address = address;
                            if (coherent) coherent->write8(core_id, address, value);
                            else memory->write8(address, value);
                        });
                } else {
                    const std::size_t nregs = static_cast<std::size_t>(((ins.raw >> 29U) & 7U)) + 1U;
                    if (!store) vector_unit.load_whole_registers(ins.rd, a, nregs, encoded_width,
                        [&](address_t address, std::size_t width) -> u64 {
                            fault_address = address;
                            if (width == 1U) return coherent ? coherent->read8(core_id, address) : memory->read8(address);
                            if (width == 2U) return coherent ? coherent->read16(core_id, address) : memory->read16(address);
                            if (width == 4U) return coherent ? coherent->read32(core_id, address) : memory->read32(address);
                            return coherent ? coherent->read64(core_id, address) : memory->read64(address);
                        });
                    else vector_unit.store_whole_registers(ins.rd, a, nregs, encoded_width,
                        [&](address_t address, u64 value, std::size_t width) {
                            fault_address = address;
                            if (width == 1U) {
                                if (coherent) coherent->write8(core_id, address, static_cast<u8>(value));
                                else memory->write8(address, static_cast<u8>(value));
                            } else if (width == 2U) {
                                if (coherent) coherent->write16(core_id, address, static_cast<u16>(value));
                                else memory->write16(address, static_cast<u16>(value));
                            } else if (width == 4U) {
                                if (coherent) coherent->write32(core_id, address, static_cast<u32>(value));
                                else memory->write32(address, static_cast<u32>(value));
                            } else {
                                if (coherent) coherent->write64(core_id, address, value);
                                else memory->write64(address, value);
                            }
                        });
                }
                break;
            }
            fault_address = a;
            auto read_element = [&](address_t address, std::size_t element_width) -> u64 {
                fault_address = address;
                if (element_width == 1U) return coherent ? coherent->read8(core_id, address) : memory->read8(address);
                if (element_width == 2U) return coherent ? coherent->read16(core_id, address) : memory->read16(address);
                if (element_width == 4U) return coherent ? coherent->read32(core_id, address) : memory->read32(address);
                return coherent ? coherent->read64(core_id, address) : memory->read64(address);
            };
            auto write_element = [&](address_t address, u64 value, std::size_t element_width) {
                fault_address = address;
                if (element_width == 1U) {
                    if (coherent) coherent->write8(core_id, address, static_cast<u8>(value));
                    else memory->write8(address, static_cast<u8>(value));
                } else if (element_width == 2U) {
                    if (coherent) coherent->write16(core_id, address, static_cast<u16>(value));
                    else memory->write16(address, static_cast<u16>(value));
                } else if (element_width == 4U) {
                    if (coherent) coherent->write32(core_id, address, static_cast<u32>(value));
                    else memory->write32(address, static_cast<u32>(value));
                } else {
                    if (coherent) coherent->write64(core_id, address, value);
                    else memory->write64(address, value);
                }
            };
            const bool unmasked = ((ins.raw >> 25U) & 1U) != 0;
            if (indexed) {
                if (!store) vector_unit.load_indexed(ins.rd, a, ins.rs2, encoded_width, read_element, unmasked);
                else vector_unit.store_indexed(ins.rd, a, ins.rs2, encoded_width, write_element, unmasked);
            } else if (fault_first) {
                vector_unit.load_fault_only_first(ins.rd, a, data_width, read_element, unmasked);
            } else if (!store) {
                vector_unit.load_elements(ins.rd, a, stride, data_width, read_element, unmasked);
            } else {
                vector_unit.store_elements(ins.rd, a, stride, data_width, write_element, unmasked);
            }
            break;
        }

 default: throw DecodeError("Unsupported RVV instruction in OoO core");
 }
 return result;
}
} // namespace

std::vector<OoInstruction> OoOCore::decode_rv64(const std::vector<u32>& program) {
    Decoder decoder;
    std::vector<OoInstruction> decoded;
    decoded.reserve(program.size());
    for (std::size_t pc = 0; pc < program.size(); ++pc) {
        if (program[pc] == 0x0000100FU) {
            OoInstruction fence_i{};
            fence_i.opcode = OoOpcode::Fence;
            fence_i.raw = program[pc];
            decoded.push_back(fence_i); // No modeled I-cache: serializing no-op.
            continue;
        }
        const Instruction ins = decoder.decode(program[pc]);
        OoInstruction out{};
        out.raw = program[pc];
        out.has_explicit_pc = true;
        out.pc_bytes = static_cast<u64>(pc) * 4U;
        out.instruction_length = 4;
        out.ialign_16 = false;
        if (!ins.valid()) {
            out.opcode = OoOpcode::Illegal;
            decoded.push_back(out);
            continue;
        }
        out.rd = ins.rd;
        out.rs1 = ins.rs1;
        out.rs2 = ins.rs2;
        out.immediate = ins.immediate;
        switch (ins.opcode) {
        case Opcode::Jal: {
            // Preserve the architectural byte address. Target alignment and
            // fetchability are runtime exceptions, not decode-time failures.
            const u64 target_bytes = static_cast<u64>(pc * 4U) +
                static_cast<u64>(ins.immediate);
            out.opcode = ins.rd == 0 ? OoOpcode::Jump : OoOpcode::JumpAndLink;
            out.immediate = std::bit_cast<i64>(target_bytes);
            out.target_is_byte_address = true;
            out.link_value = static_cast<u64>((pc + 1U) * 4U);
            break;
        }
        case Opcode::Jalr:
            out.opcode = ins.rd == 0 ? OoOpcode::JumpRegister : OoOpcode::JumpRegisterAndLink;
            out.link_value = static_cast<u64>((pc + 1U) * 4U);
            break;
        case Opcode::Lui:
            out.opcode = OoOpcode::LoadUpperImmediate;
            break;
        case Opcode::Auipc:
            out.opcode = OoOpcode::AddUpperImmediate;
            out.immediate = static_cast<i64>(
                static_cast<u64>(pc * 4U) + static_cast<u64>(ins.immediate));
            break;
        case Opcode::Addi: out.opcode = OoOpcode::AddImmediate; break;
        case Opcode::Andi: out.opcode = OoOpcode::AndImmediate; break;
        case Opcode::Ori: out.opcode = OoOpcode::OrImmediate; break;
        case Opcode::Xori: out.opcode = OoOpcode::XorImmediate; break;
        case Opcode::Slli: out.opcode = OoOpcode::ShiftLeftImmediate; break;
        case Opcode::Srli: out.opcode = OoOpcode::ShiftRightLogicalImmediate; break;
        case Opcode::Srai: out.opcode = OoOpcode::ShiftRightArithmeticImmediate; break;
        case Opcode::Slti: out.opcode = OoOpcode::SetLessThanImmediate; break;
        case Opcode::Sltiu: out.opcode = OoOpcode::SetLessThanUnsignedImmediate; break;
        case Opcode::And: out.opcode = OoOpcode::And; break;
        case Opcode::Or: out.opcode = OoOpcode::Or; break;
        case Opcode::Xor: out.opcode = OoOpcode::Xor; break;
        case Opcode::Sll: out.opcode = OoOpcode::ShiftLeft; break;
        case Opcode::Srl: out.opcode = OoOpcode::ShiftRightLogical; break;
        case Opcode::Sra: out.opcode = OoOpcode::ShiftRightArithmetic; break;
        case Opcode::Slt: out.opcode = OoOpcode::SetLessThan; break;
        case Opcode::Sltu: out.opcode = OoOpcode::SetLessThanUnsigned; break;
        case Opcode::Add:
            out.opcode = OoOpcode::Add;
            break;
        case Opcode::Sub:
            out.opcode = OoOpcode::Sub;
            break;
        case Opcode::Mul: out.opcode = OoOpcode::Mul; break;
        case Opcode::Mulh: out.opcode = OoOpcode::MulHigh; break;
        case Opcode::Mulhsu: out.opcode = OoOpcode::MulHighSignedUnsigned; break;
        case Opcode::Mulhu: out.opcode = OoOpcode::MulHighUnsigned; break;
        case Opcode::Div: out.opcode = OoOpcode::Div; break;
        case Opcode::Divu: out.opcode = OoOpcode::DivUnsigned; break;
        case Opcode::Rem: out.opcode = OoOpcode::Remainder; break;
        case Opcode::Remu: out.opcode = OoOpcode::RemainderUnsigned; break;
        case Opcode::Addw: out.opcode = OoOpcode::AddWord; break;
        case Opcode::Subw: out.opcode = OoOpcode::SubWord; break;
        case Opcode::Mulw: out.opcode = OoOpcode::MultiplyWord; break;
        case Opcode::Divw: out.opcode = OoOpcode::DivideWord; break;
        case Opcode::Divuw: out.opcode = OoOpcode::DivideWordUnsigned; break;
        case Opcode::Remw: out.opcode = OoOpcode::RemainderWord; break;
        case Opcode::Remuw: out.opcode = OoOpcode::RemainderWordUnsigned; break;
        case Opcode::Sllw: out.opcode = OoOpcode::ShiftLeftWord; break;
        case Opcode::Srlw: out.opcode = OoOpcode::ShiftRightLogicalWord; break;
        case Opcode::Sraw: out.opcode = OoOpcode::ShiftRightArithmeticWord; break;
        case Opcode::Addiw: out.opcode = OoOpcode::AddImmediateWord; break;
        case Opcode::Slliw: out.opcode = OoOpcode::ShiftLeftImmediateWord; break;
        case Opcode::Srliw: out.opcode = OoOpcode::ShiftRightLogicalImmediateWord; break;
        case Opcode::Sraiw: out.opcode = OoOpcode::ShiftRightArithmeticImmediateWord; break;
        case Opcode::Beq: case Opcode::Bne: case Opcode::Blt: case Opcode::Bge:
        case Opcode::Bltu: case Opcode::Bgeu: {
            const u64 target_bytes = static_cast<u64>(pc * 4U) +
                static_cast<u64>(ins.immediate);
            switch (ins.opcode) {
            case Opcode::Beq: out.opcode = OoOpcode::BranchEqual; break;
            case Opcode::Bne: out.opcode = OoOpcode::BranchNotEqual; break;
            case Opcode::Blt: out.opcode = OoOpcode::BranchLessThan; break;
            case Opcode::Bge: out.opcode = OoOpcode::BranchGreaterEqual; break;
            case Opcode::Bltu: out.opcode = OoOpcode::BranchLessThanUnsigned; break;
            case Opcode::Bgeu: out.opcode = OoOpcode::BranchGreaterEqualUnsigned; break;
            default: break;
            }
            out.immediate = std::bit_cast<i64>(target_bytes);
            out.target_is_byte_address = true;
            break;
        }
        case Opcode::Flw: out.opcode = OoOpcode::Load; out.memory_width = 4; out.unsigned_load = true; out.fp_destination = true; break;
        case Opcode::Fld: out.opcode = OoOpcode::Load; out.memory_width = 8; out.fp_destination = true; break;
        case Opcode::Fsw: out.opcode = OoOpcode::Store; out.memory_width = 4; out.fp_source2 = true; break;
        case Opcode::Fsd: out.opcode = OoOpcode::Store; out.memory_width = 8; out.fp_source2 = true; break;
        case Opcode::FsqrtS: out.opcode = OoOpcode::FpSqrtS; out.fp_destination = true; out.fp_source1 = true; break;
        case Opcode::FsqrtD: out.opcode = OoOpcode::FpSqrtD; out.fp_destination = true; out.fp_source1 = true; break;
        case Opcode::FmaddS: out.opcode = OoOpcode::FpFmaddS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FmsubS: out.opcode = OoOpcode::FpFmsubS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FnmsubS: out.opcode = OoOpcode::FpFnmsubS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FnmaddS: out.opcode = OoOpcode::FpFnmaddS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FmaddD: out.opcode = OoOpcode::FpFmaddD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FmsubD: out.opcode = OoOpcode::FpFmsubD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FnmsubD: out.opcode = OoOpcode::FpFnmsubD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FnmaddD: out.opcode = OoOpcode::FpFnmaddD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FaddS: out.opcode = OoOpcode::FpAddS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FsubS: out.opcode = OoOpcode::FpSubS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FmulS: out.opcode = OoOpcode::FpMulS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FdivS: out.opcode = OoOpcode::FpDivS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FminS: out.opcode = OoOpcode::FpMinS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FmaxS: out.opcode = OoOpcode::FpMaxS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FsgnjS: out.opcode = OoOpcode::FpSignInjectS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FsgnjnS: out.opcode = OoOpcode::FpSignInjectNegateS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FsgnjxS: out.opcode = OoOpcode::FpSignInjectXorS; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FeqS: out.opcode = OoOpcode::FpEqualS; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FltS: out.opcode = OoOpcode::FpLessS; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FleS: out.opcode = OoOpcode::FpLessEqualS; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FaddD: out.opcode = OoOpcode::FpAddD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FsubD: out.opcode = OoOpcode::FpSubD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FmulD: out.opcode = OoOpcode::FpMulD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FdivD: out.opcode = OoOpcode::FpDivD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FminD: out.opcode = OoOpcode::FpMinD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FmaxD: out.opcode = OoOpcode::FpMaxD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FsgnjD: out.opcode = OoOpcode::FpSignInjectD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FsgnjnD: out.opcode = OoOpcode::FpSignInjectNegateD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FsgnjxD: out.opcode = OoOpcode::FpSignInjectXorD; out.fp_destination = true; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FeqD: out.opcode = OoOpcode::FpEqualD; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FltD: out.opcode = OoOpcode::FpLessD; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FleD: out.opcode = OoOpcode::FpLessEqualD; out.fp_source1 = out.fp_source2 = true; break;
        case Opcode::FclassS: out.opcode = OoOpcode::FpClassS; out.fp_source1 = true; break;
        case Opcode::FclassD: out.opcode = OoOpcode::FpClassD; out.fp_source1 = true; break;
        case Opcode::FmvXW: out.opcode = OoOpcode::FpMoveToIntW; out.fp_source1 = true; break;
        case Opcode::FmvXD: out.opcode = OoOpcode::FpMoveToIntD; out.fp_source1 = true; break;
        case Opcode::FmvWX: out.opcode = OoOpcode::FpMoveFromIntW; out.fp_destination = true; break;
        case Opcode::FmvDX: out.opcode = OoOpcode::FpMoveFromIntD; out.fp_destination = true; break;
        case Opcode::FcvtWS: out.opcode = OoOpcode::FpConvertToIntWS; out.fp_source1 = true; break;
        case Opcode::FcvtWUS: out.opcode = OoOpcode::FpConvertToIntWUS; out.fp_source1 = true; break;
        case Opcode::FcvtLS: out.opcode = OoOpcode::FpConvertToIntLS; out.fp_source1 = true; break;
        case Opcode::FcvtLUS: out.opcode = OoOpcode::FpConvertToIntLUS; out.fp_source1 = true; break;
        case Opcode::FcvtWD: out.opcode = OoOpcode::FpConvertToIntWD; out.fp_source1 = true; break;
        case Opcode::FcvtWUD: out.opcode = OoOpcode::FpConvertToIntWUD; out.fp_source1 = true; break;
        case Opcode::FcvtLD: out.opcode = OoOpcode::FpConvertToIntLD; out.fp_source1 = true; break;
        case Opcode::FcvtLUD: out.opcode = OoOpcode::FpConvertToIntLUD; out.fp_source1 = true; break;
        case Opcode::FcvtSW: out.opcode = OoOpcode::FpConvertFromIntSW; out.fp_destination = true; break;
        case Opcode::FcvtSWU: out.opcode = OoOpcode::FpConvertFromIntSWU; out.fp_destination = true; break;
        case Opcode::FcvtSL: out.opcode = OoOpcode::FpConvertFromIntSL; out.fp_destination = true; break;
        case Opcode::FcvtSLU: out.opcode = OoOpcode::FpConvertFromIntSLU; out.fp_destination = true; break;
        case Opcode::FcvtDW: out.opcode = OoOpcode::FpConvertFromIntDW; out.fp_destination = true; break;
        case Opcode::FcvtDWU: out.opcode = OoOpcode::FpConvertFromIntDWU; out.fp_destination = true; break;
        case Opcode::FcvtDL: out.opcode = OoOpcode::FpConvertFromIntDL; out.fp_destination = true; break;
        case Opcode::FcvtDLU: out.opcode = OoOpcode::FpConvertFromIntDLU; out.fp_destination = true; break;
        case Opcode::FcvtSD: out.opcode = OoOpcode::FpConvertSD; out.fp_source1 = true; out.fp_destination = true; break;
        case Opcode::FcvtDS: out.opcode = OoOpcode::FpConvertDS; out.fp_source1 = true; out.fp_destination = true; break;
        case Opcode::Csrrw: out.opcode = OoOpcode::CsrReadWrite; break;
        case Opcode::Csrrs: out.opcode = OoOpcode::CsrReadSet; break;
        case Opcode::Csrrc: out.opcode = OoOpcode::CsrReadClear; break;
        case Opcode::Csrrwi: out.opcode = OoOpcode::CsrReadWriteImmediate; out.csr_immediate = true; break;
        case Opcode::Csrrsi: out.opcode = OoOpcode::CsrReadSetImmediate; out.csr_immediate = true; break;
        case Opcode::Csrrci: out.opcode = OoOpcode::CsrReadClearImmediate; out.csr_immediate = true; break;
        case Opcode::Ecall: out.opcode = OoOpcode::Ecall; break;
        case Opcode::Mret: out.opcode = OoOpcode::Mret; break;
        case Opcode::Vsetvli: case Opcode::Vsetivli: case Opcode::Vsetvl:
        case Opcode::VaddVV: case Opcode::VsubVV: case Opcode::VmulVV:
        case Opcode::VdivuVV: case Opcode::VdivVV: case Opcode::VremuVV: case Opcode::VremVV:
        case Opcode::VandVV: case Opcode::VorVV: case Opcode::VxorVV:
        case Opcode::VaddVX: case Opcode::VsubVX: case Opcode::VmulVX:
        case Opcode::VdivuVX: case Opcode::VdivVX: case Opcode::VremuVX: case Opcode::VremVX:
        case Opcode::VandVX: case Opcode::VorVX: case Opcode::VxorVX:
        case Opcode::VaddVI: case Opcode::VrsubVI: case Opcode::VandVI: case Opcode::VorVI: case Opcode::VxorVI:
        case Opcode::VminuVV: case Opcode::VminVV: case Opcode::VmaxuVV: case Opcode::VmaxVV:
        case Opcode::VminuVX: case Opcode::VminVX: case Opcode::VmaxuVX: case Opcode::VmaxVX:
        case Opcode::VshiftLeftVV: case Opcode::VshiftRightVV: case Opcode::VshiftRightArithmeticVV:
        case Opcode::VshiftLeftVX: case Opcode::VshiftRightVX: case Opcode::VshiftRightArithmeticVX:
        case Opcode::VshiftLeftVI: case Opcode::VshiftRightVI: case Opcode::VshiftRightArithmeticVI:
        case Opcode::VmseqVV: case Opcode::VmsneVV: case Opcode::VmsltuVV: case Opcode::VmsltVV:
        case Opcode::VmsleuVV: case Opcode::VmsleVV: case Opcode::VmsgtuVV: case Opcode::VmsgtVV:
        case Opcode::VmseqVX: case Opcode::VmsneVX: case Opcode::VmsltuVX: case Opcode::VmsltVX:
        case Opcode::VmsleuVX: case Opcode::VmsleVX: case Opcode::VmsgtuVX: case Opcode::VmsgtVX:
        case Opcode::VmseqVI: case Opcode::VmsneVI: case Opcode::VmsleuVI: case Opcode::VmsleVI:
        case Opcode::VmsgtuVI: case Opcode::VmsgtVI:
        case Opcode::VredsumVS: case Opcode::VredandVS: case Opcode::VredorVS: case Opcode::VredxorVS:
        case Opcode::VredminuVS: case Opcode::VredminVS: case Opcode::VredmaxuVS: case Opcode::VredmaxVS:
        case Opcode::VmandnotMM: case Opcode::VmandMM: case Opcode::VmorMM: case Opcode::VmxorMM:
        case Opcode::VmornotMM: case Opcode::VmnandMM: case Opcode::VmnorMM: case Opcode::VmxnorMM:
        case Opcode::VcpopM: case Opcode::VfirstM:
        case Opcode::VmsbfM: case Opcode::VmsofM: case Opcode::VmsifM: case Opcode::ViotaM: case Opcode::VidV:
        case Opcode::VrgatherVV: case Opcode::VrgatherVX: case Opcode::VrgatherVI:
        case Opcode::VslideUpVX: case Opcode::VslideDownVX: case Opcode::VslideUpVI: case Opcode::VslideDownVI:
        case Opcode::Vslide1UpVX: case Opcode::Vslide1DownVX: case Opcode::VcompressVM:
        case Opcode::Vle8: case Opcode::Vle16: case Opcode::Vle32: case Opcode::Vle64:
        case Opcode::Vse8: case Opcode::Vse16: case Opcode::Vse32: case Opcode::Vse64:
        case Opcode::Vle8Strided: case Opcode::Vle16Strided: case Opcode::Vle32Strided: case Opcode::Vle64Strided:
        case Opcode::Vse8Strided: case Opcode::Vse16Strided: case Opcode::Vse32Strided: case Opcode::Vse64Strided:
        case Opcode::Vle8IndexedUnordered: case Opcode::Vle16IndexedUnordered:
        case Opcode::Vle32IndexedUnordered: case Opcode::Vle64IndexedUnordered:
        case Opcode::Vle8IndexedOrdered: case Opcode::Vle16IndexedOrdered:
        case Opcode::Vle32IndexedOrdered: case Opcode::Vle64IndexedOrdered:
        case Opcode::Vse8IndexedUnordered: case Opcode::Vse16IndexedUnordered:
        case Opcode::Vse32IndexedUnordered: case Opcode::Vse64IndexedUnordered:
        case Opcode::Vse8IndexedOrdered: case Opcode::Vse16IndexedOrdered:
        case Opcode::Vse32IndexedOrdered: case Opcode::Vse64IndexedOrdered:
        case Opcode::VleMask: case Opcode::VseMask: case Opcode::VleWhole: case Opcode::VseWhole:
        case Opcode::Vle8FF: case Opcode::Vle16FF: case Opcode::Vle32FF: case Opcode::Vle64FF:
            out.opcode = OoOpcode::Vector;
            out.vector_scalar_destination = ins.opcode == Opcode::Vsetvli ||
                ins.opcode == Opcode::Vsetivli || ins.opcode == Opcode::Vsetvl ||
                ins.opcode == Opcode::VcpopM || ins.opcode == Opcode::VfirstM;
            break;
        case Opcode::Ebreak:
            out.opcode = OoOpcode::Halt;
            break;
        case Opcode::Lb: case Opcode::Lh: case Opcode::Lw: case Opcode::Ld:
        case Opcode::Lbu: case Opcode::Lhu: case Opcode::Lwu:
            out.opcode = OoOpcode::Load;
            out.memory_width = ins.opcode == Opcode::Lb || ins.opcode == Opcode::Lbu ? 1 :
                ins.opcode == Opcode::Lh || ins.opcode == Opcode::Lhu ? 2 :
                ins.opcode == Opcode::Ld ? 8 : 4;
            out.unsigned_load = ins.opcode == Opcode::Lbu || ins.opcode == Opcode::Lhu || ins.opcode == Opcode::Lwu;
            break;
        case Opcode::Sb: case Opcode::Sh: case Opcode::Sw: case Opcode::Sd:
            out.opcode = OoOpcode::Store;
            out.memory_width = ins.opcode == Opcode::Sb ? 1 : ins.opcode == Opcode::Sh ? 2 :
                ins.opcode == Opcode::Sw ? 4 : 8;
            break;
        case Opcode::Atomic:
            out.opcode = OoOpcode::Atomic;
            out.immediate = static_cast<i64>((ins.raw >> 27U) & 0x1FU);
            out.memory_width = ins.funct3 == 2 ? 4 : 8;
            break;
        case Opcode::Fence:
            out.opcode = OoOpcode::Fence;
            out.rd = 0;
            out.rs1 = 0;
            out.rs2 = 0;
            break;
        default:
            out.opcode = OoOpcode::Illegal;
            break;
        }
        decoded.push_back(out);
    }
    return decoded;
}

std::vector<OoInstruction> OoOCore::decode_rv64c(const std::vector<u16>& halfwords) {
    struct EncodedInstruction {
        u32 decoded_raw = 0;
        u32 original_raw = 0;
        u64 pc = 0;
        u8 length = 2;
    };
    std::vector<EncodedInstruction> encoded;
    encoded.reserve(halfwords.size());
    Decoder decoder;
    for (std::size_t offset = 0; offset < halfwords.size();) {
        const u16 first = halfwords[offset];
        EncodedInstruction item{};
        item.pc = static_cast<u64>(offset) * 2U;
        item.original_raw = first;
        if ((first & 3U) != 3U) {
            item.decoded_raw = RV64CDecompressor::decompress(first).value_or(0xFFFFFFFFU);
            item.length = 2;
            ++offset;
        } else if (RV64CDecompressor::is_32bit_prefix(first) && offset + 1U < halfwords.size()) {
            item.decoded_raw = static_cast<u32>(first) |
                (static_cast<u32>(halfwords[offset + 1U]) << 16U);
            item.original_raw = item.decoded_raw;
            item.length = 4;
            offset += 2U;
        } else {
            // Reserved/unsupported longer prefixes and truncated 32-bit words
            // become precise illegal-instruction entries rather than reads
            // beyond the supplied instruction stream.
            item.decoded_raw = 0xFFFFFFFFU;
            item.length = 2;
            ++offset;
        }
        encoded.push_back(item);
    }

    std::vector<OoInstruction> decoded;
    decoded.reserve(encoded.size());
    for (const auto& item : encoded) {
        const Instruction ins = decoder.decode(item.decoded_raw);
        OoInstruction out{};
        out.raw = item.original_raw;
        out.pc_bytes = item.pc;
        out.instruction_length = item.length;
        out.has_explicit_pc = true;
        out.ialign_16 = true;
        if (!ins.valid()) {
            out.opcode = OoOpcode::Illegal;
            decoded.push_back(out);
            continue;
        }

        out.rd = ins.rd;
        out.rs1 = ins.rs1;
        out.rs2 = ins.rs2;
        out.immediate = ins.immediate;
        if (ins.opcode == Opcode::Jal || ins.opcode == Opcode::Beq ||
            ins.opcode == Opcode::Bne || ins.opcode == Opcode::Blt ||
            ins.opcode == Opcode::Bge || ins.opcode == Opcode::Bltu ||
            ins.opcode == Opcode::Bgeu) {
            const i64 target = static_cast<i64>(item.pc) + ins.immediate;
            out.immediate = target;
            out.target_is_byte_address = true;
            out.link_value = item.pc + item.length;
            if (ins.opcode == Opcode::Jal) {
                out.opcode = ins.rd == 0 ? OoOpcode::Jump : OoOpcode::JumpAndLink;
            } else {
                switch (ins.opcode) {
                case Opcode::Beq: out.opcode = OoOpcode::BranchEqual; break;
                case Opcode::Bne: out.opcode = OoOpcode::BranchNotEqual; break;
                case Opcode::Blt: out.opcode = OoOpcode::BranchLessThan; break;
                case Opcode::Bge: out.opcode = OoOpcode::BranchGreaterEqual; break;
                case Opcode::Bltu: out.opcode = OoOpcode::BranchLessThanUnsigned; break;
                case Opcode::Bgeu: out.opcode = OoOpcode::BranchGreaterEqualUnsigned; break;
                default: out.opcode = OoOpcode::Illegal; break;
                }
            }
        } else {
            out = decode_rv64({item.decoded_raw}).front();
            out.raw = item.original_raw;
            out.pc_bytes = item.pc;
            out.instruction_length = item.length;
            out.has_explicit_pc = true;
            out.ialign_16 = true;
            if (out.opcode == OoOpcode::AddUpperImmediate)
                out.immediate = static_cast<i64>(item.pc) + ins.immediate;
            if (out.opcode == OoOpcode::JumpRegisterAndLink)
                out.link_value = item.pc + item.length;
        }
        decoded.push_back(out);
    }
    return decoded;
}

OoOCore::OoOCore(std::vector<OoInstruction> program, OoOConfig config)
    : program_(std::move(program)), config_(config) {
    if (std::any_of(program_.begin(), program_.end(), [](const OoInstruction& ins) {
        if (ins.opcode == OoOpcode::Load || ins.opcode == OoOpcode::Store) return true;
        if (ins.opcode == OoOpcode::Vector) {
            const Instruction decoded = Decoder{}.decode(ins.raw);
            return is_vector_memory_opcode(decoded.opcode);
        }
        return false;
    })) throw Error(ErrorCode::InvalidConfiguration,
        "Memory instructions require the OoO memory constructor");
    if (config_.physical_registers <= architectural_registers ||
        config_.reorder_buffer_entries == 0 ||
        config_.reservation_station_entries == 0 ||
        config_.dispatch_width == 0 || config_.issue_width == 0 ||
        config_.commit_width == 0 || config_.multiply_latency == 0 ||
        config_.divide_latency == 0) {
        throw Error(ErrorCode::InvalidConfiguration, "Invalid out-of-order core configuration");
    }
    reset();
}

OoOCore::OoOCore(std::vector<OoInstruction> program, memory::Memory& memory, OoOConfig config)
    : program_(std::move(program)), config_(config), memory_(&memory) {
    if (config_.physical_registers <= architectural_registers ||
        config_.reorder_buffer_entries == 0 || config_.reservation_station_entries == 0 ||
        config_.dispatch_width == 0 || config_.issue_width == 0 || config_.commit_width == 0 ||
        config_.multiply_latency == 0 || config_.divide_latency == 0)
        throw Error(ErrorCode::InvalidConfiguration, "Invalid out-of-order core configuration");
    for (const auto& instruction : program_) {
        if ((instruction.opcode == OoOpcode::Load || instruction.opcode == OoOpcode::Store) &&
            instruction.memory_width != 1 && instruction.memory_width != 2 &&
            instruction.memory_width != 4 && instruction.memory_width != 8)
            throw Error(ErrorCode::InvalidConfiguration, "Invalid OoO memory access width");
        if (instruction.opcode == OoOpcode::Atomic)
            throw Error(ErrorCode::InvalidConfiguration,
                "OoO RV64A instructions require the coherent-memory constructor");
    }
    reset();
}

OoOCore::OoOCore(std::vector<OoInstruction> program, memory::Memory& memory,
                 memory::CoherentMemory& coherent, std::size_t core_id, OoOConfig config)
    : program_(std::move(program)), config_(config), memory_(&memory),
      coherent_(&coherent), core_id_(core_id) {
    if (core_id_ >= coherent_->core_count())
        throw Error(ErrorCode::InvalidConfiguration, "OoO coherent-memory core index is out of range");
    if (config_.physical_registers <= architectural_registers ||
        config_.reorder_buffer_entries == 0 || config_.reservation_station_entries == 0 ||
        config_.dispatch_width == 0 || config_.issue_width == 0 || config_.commit_width == 0 ||
        config_.multiply_latency == 0 || config_.divide_latency == 0)
        throw Error(ErrorCode::InvalidConfiguration, "Invalid out-of-order core configuration");
    for (const auto& instruction : program_) {
        if ((instruction.opcode == OoOpcode::Load || instruction.opcode == OoOpcode::Store) &&
            instruction.memory_width != 1 && instruction.memory_width != 2 &&
            instruction.memory_width != 4 && instruction.memory_width != 8)
            throw Error(ErrorCode::InvalidConfiguration, "Invalid OoO memory access width");
        if (instruction.opcode == OoOpcode::Atomic &&
            instruction.memory_width != 4 && instruction.memory_width != 8)
            throw Error(ErrorCode::InvalidConfiguration, "Invalid OoO atomic access width");
    }
    reset();
}

void OoOCore::reset() {
    rename_map_.fill(0);
    physical_.assign(config_.physical_registers, {});
    physical_fp_.assign(config_.physical_registers, {});
    free_physical_.clear();
    retired_physical_.clear();
    free_fp_physical_.clear();
    retired_fp_physical_.clear();
    rob_.clear();
    stations_.clear();
    executing_.clear();
    load_store_queue_.clear();
    architectural_.fill(0);
    architectural_fp_.fill(0);
    fp_rename_map_.fill(0);
    pc_ = 0;
    architectural_pc_ = 0;
    ialign_16_ = std::any_of(program_.begin(), program_.end(),
        [](const OoInstruction& instruction) { return instruction.ialign_16; });
    next_sequence_ = 0;
    halt_dispatched_ = false;
    halted_ = false;
    recovery_pending_ = false;
    recovery_sequence_ = 0;
    recovery_target_ = 0;
    stats_ = {};
    trap_ = {};
    csrs_.reset();
    vector_unit_.reset();

    // Physical register zero is the immutable architectural x0.
    physical_[0] = {0, true};
    for (std::size_t i = 1; i < architectural_registers; ++i) {
        rename_map_[i] = i;
        physical_[i] = {0, true};
    }
    for (std::size_t i = architectural_registers; i < physical_.size(); ++i) {
        free_physical_.push_back(i);
        free_fp_physical_.push_back(i);
    }
    for (std::size_t i = 0; i < architectural_registers; ++i) {
        fp_rename_map_[i] = i;
        physical_fp_[i] = {0, true};
    }
}

u64 OoOCore::instruction_pc(std::size_t index) const noexcept {
    if (index >= program_.size()) return architectural_pc_;
    const auto& instruction = program_[index];
    return instruction.has_explicit_pc
        ? instruction.pc_bytes : static_cast<u64>(index) * 4U;
}

std::optional<std::size_t> OoOCore::instruction_index(u64 byte_pc) const noexcept {
    for (std::size_t index = 0; index < program_.size(); ++index) {
        if (instruction_pc(index) == byte_pc) return index;
    }
    return std::nullopt;
}

bool OoOCore::drained() const noexcept {
    return pc_ >= program_.size() && rob_.empty() && stations_.empty() &&
        executing_.empty() && load_store_queue_.empty();
}

u64 OoOCore::read_register(u8 index) const {
    if (index >= architectural_registers)
        throw std::out_of_range("Architectural register index out of range");
    return index == 0 ? 0 : architectural_[index];
}

u64 OoOCore::read_fp_register(u8 index) const {
    if (index >= architectural_registers)
        throw std::out_of_range("Floating-point register index out of range");
    return architectural_fp_[index];
}

void OoOCore::write_fp_register(u8 index, u64 value) {
    if (index >= architectural_registers)
        throw std::out_of_range("Floating-point register index out of range");
    if (stats_.cycles != 0 || !rob_.empty() || !stations_.empty() || !executing_.empty())
        throw Error(ErrorCode::IllegalOperation, "FP registers can only be initialized before OoO execution");
    architectural_fp_[index] = value;
    const auto physical = fp_rename_map_[index];
    physical_fp_[physical] = {value, true};
}

cycle_t OoOCore::latency(OoOpcode opcode) const noexcept {
    if (opcode == OoOpcode::Mul || opcode == OoOpcode::MulHigh ||
        opcode == OoOpcode::MulHighSignedUnsigned || opcode == OoOpcode::MulHighUnsigned ||
        opcode == OoOpcode::MultiplyWord || opcode == OoOpcode::FpMulS ||
        opcode == OoOpcode::FpMulD) return config_.multiply_latency;
    if (opcode == OoOpcode::Div || opcode == OoOpcode::DivUnsigned ||
        opcode == OoOpcode::Remainder || opcode == OoOpcode::RemainderUnsigned ||
        opcode == OoOpcode::DivideWord || opcode == OoOpcode::DivideWordUnsigned ||
        opcode == OoOpcode::RemainderWord || opcode == OoOpcode::RemainderWordUnsigned ||
        opcode == OoOpcode::FpDivS || opcode == OoOpcode::FpDivD)
        return config_.divide_latency;
    return 1;
}

bool OoOCore::can_dispatch(const OoInstruction& instruction) const noexcept {
    if (rob_.size() >= config_.reorder_buffer_entries ||
        stations_.size() >= config_.reservation_station_entries)
        return false;
    const bool writes_rd = instruction.fp_destination || (instruction.vector_scalar_destination && instruction.rd != 0) ||
        (instruction.rd != 0 && instruction.opcode != OoOpcode::Vector && instruction.opcode != OoOpcode::Halt &&
         instruction.opcode != OoOpcode::Store && instruction.opcode != OoOpcode::Fence &&
         instruction.opcode != OoOpcode::Ecall && instruction.opcode != OoOpcode::Mret &&
         instruction.opcode != OoOpcode::Illegal);
    return !writes_rd || (instruction.fp_destination
        ? !free_fp_physical_.empty() : !free_physical_.empty());
}

void OoOCore::dispatch() {
    std::size_t count = 0;
    while (pc_ < program_.size() && count < config_.dispatch_width &&
           !halt_dispatched_) {
        const auto& instruction = program_[pc_];
        const bool vector_csr_instruction = is_csr_opcode(instruction.opcode) &&
            is_vector_csr(static_cast<u16>(instruction.raw >> 20U));
        if (!rob_.empty() && (rob_.back().opcode == OoOpcode::Vector ||
            (is_csr_opcode(rob_.back().opcode) && is_vector_csr(rob_.back().csr_address)))) break;
        if ((instruction.opcode == OoOpcode::Vector || vector_csr_instruction) && !rob_.empty()) break;
        if (!can_dispatch(instruction)) {
            if (rob_.size() >= config_.reorder_buffer_entries) ++stats_.rob_stalls;
            else if (stations_.size() >= config_.reservation_station_entries)
                ++stats_.reservation_stalls;
            else ++stats_.rename_stalls;
            break;
        }

        const bool fused_fp = instruction.opcode == OoOpcode::FpFmaddS ||
            instruction.opcode == OoOpcode::FpFmsubS || instruction.opcode == OoOpcode::FpFnmsubS ||
            instruction.opcode == OoOpcode::FpFnmaddS || instruction.opcode == OoOpcode::FpFmaddD ||
            instruction.opcode == OoOpcode::FpFmsubD || instruction.opcode == OoOpcode::FpFnmsubD ||
            instruction.opcode == OoOpcode::FpFnmaddD;
        if (fused_fp && std::any_of(rob_.begin(), rob_.end(),
            [](const ReorderEntry& older) { return older.destination_fp; })) break;

        const bool fp_rounding = instruction.opcode == OoOpcode::FpSqrtS || instruction.opcode == OoOpcode::FpSqrtD || fused_fp || instruction.opcode == OoOpcode::FpAddS ||
            instruction.opcode == OoOpcode::FpSubS || instruction.opcode == OoOpcode::FpMulS ||
            instruction.opcode == OoOpcode::FpDivS || instruction.opcode == OoOpcode::FpAddD ||
            instruction.opcode == OoOpcode::FpSubD || instruction.opcode == OoOpcode::FpMulD ||
            instruction.opcode == OoOpcode::FpDivD ||
            (instruction.opcode >= OoOpcode::FpConvertToIntWS &&
             instruction.opcode <= OoOpcode::FpConvertToIntLUD) ||
            (instruction.opcode >= OoOpcode::FpConvertFromIntSW &&
             instruction.opcode <= OoOpcode::FpConvertFromIntDLU) ||
            instruction.opcode == OoOpcode::FpConvertSD || instruction.opcode == OoOpcode::FpConvertDS;
        const u8 encoded_rm = static_cast<u8>((instruction.raw >> 12U) & 7U);
        if (fp_rounding && encoded_rm == 7U &&
            std::any_of(rob_.begin(), rob_.end(), [](const ReorderEntry& older) {
                return older.csr_address == CSRFile::FRM || older.csr_address == CSRFile::FCSR;
            })) {
            // Dynamic FRM is architecturally ordered after older writes to FRM/FCSR.
            break;
        }

        ReorderEntry reorder{};
        reorder.sequence = next_sequence_++;
        reorder.pc = instruction_pc(pc_);
        reorder.next_pc = reorder.pc + instruction.instruction_length;
        reorder.raw_instruction = instruction.raw;
        reorder.halt = instruction.opcode == OoOpcode::Halt;
        reorder.complete = reorder.halt;
        ReservationEntry station{};
        station.rob_index = reorder.sequence;
        station.opcode = instruction.opcode;
        station.immediate = instruction.immediate;
        station.link_value = instruction.link_value;
        if (fused_fp) station.link_value = architectural_fp_[static_cast<u8>(instruction.raw >> 27U)];
        station.source1_fp = instruction.fp_source1;
        station.source2_fp = instruction.fp_source2;
        station.target_is_byte_address = instruction.target_is_byte_address;
        station.destination_fp = instruction.fp_destination;
        if (fp_rounding) {
            const u8 effective_rm = encoded_rm == 7U
                ? static_cast<u8>(csrs_.read(CSRFile::FRM)) : encoded_rm;
            if (effective_rm > 4U) {
                reorder.fault = true;
                reorder.fault_cause = OoOTrapCause::IllegalInstruction;
                reorder.fault_value = instruction.raw;
                station.rounding_mode = 0;
            } else station.rounding_mode = effective_rm;
        }
        reorder.store = instruction.opcode == OoOpcode::Store;
        reorder.fence = instruction.opcode == OoOpcode::Fence;
        reorder.atomic = instruction.opcode == OoOpcode::Atomic;
        reorder.opcode = instruction.opcode;
        reorder.destination_fp = instruction.fp_destination;
        if (instruction.opcode == OoOpcode::CsrReadWrite || instruction.opcode == OoOpcode::CsrReadSet ||
            instruction.opcode == OoOpcode::CsrReadClear || instruction.opcode == OoOpcode::CsrReadWriteImmediate ||
            instruction.opcode == OoOpcode::CsrReadSetImmediate || instruction.opcode == OoOpcode::CsrReadClearImmediate)
            reorder.csr_address = static_cast<u16>(instruction.raw >> 20U);
        reorder.atomic_operation = static_cast<u8>(instruction.immediate);
        reorder.memory_width = instruction.memory_width;
        if (instruction.opcode == OoOpcode::Vector &&
            is_vector_memory_opcode(Decoder{}.decode(instruction.raw).opcode))
            reorder.memory_width = 1; // Count one architectural vector-memory instruction at retirement.
        reorder.branch = instruction.opcode == OoOpcode::Jump || instruction.opcode == OoOpcode::JumpAndLink ||
            instruction.opcode == OoOpcode::JumpRegister || instruction.opcode == OoOpcode::JumpRegisterAndLink ||
            instruction.opcode == OoOpcode::BranchEqual || instruction.opcode == OoOpcode::BranchNotEqual ||
            instruction.opcode == OoOpcode::BranchLessThan || instruction.opcode == OoOpcode::BranchGreaterEqual ||
            instruction.opcode == OoOpcode::BranchLessThanUnsigned ||
            instruction.opcode == OoOpcode::BranchGreaterEqualUnsigned;
        if (reorder.branch) {
            // Target validity is checked when the branch resolves. Raising a
            // host exception during dispatch would bypass precise architectural
            // instruction-access-fault handling and older ROB retirement.
            reorder.rename_checkpoint = rename_map_;
            reorder.fp_rename_checkpoint = fp_rename_map_;
        }

        if (instruction.opcode != OoOpcode::Halt) {
            if (instruction.rs1 >= architectural_registers ||
                instruction.rs2 >= architectural_registers ||
                instruction.rd >= architectural_registers)
                throw Error(ErrorCode::InvalidInstruction, "Out-of-range architectural register in OoO instruction");

            const bool csr_operation = instruction.opcode == OoOpcode::CsrReadWrite ||
                instruction.opcode == OoOpcode::CsrReadSet || instruction.opcode == OoOpcode::CsrReadClear ||
                instruction.opcode == OoOpcode::CsrReadWriteImmediate ||
                instruction.opcode == OoOpcode::CsrReadSetImmediate ||
                instruction.opcode == OoOpcode::CsrReadClearImmediate;
            if (csr_operation && instruction.csr_immediate) {
                station.value1 = instruction.rs1;
            } else if (instruction.opcode == OoOpcode::Vector) {
                station.value1 = architectural_[instruction.rs1];
                station.value2 = architectural_[instruction.rs2];
            } else if (instruction.opcode != OoOpcode::Jump && instruction.opcode != OoOpcode::JumpAndLink &&
                instruction.opcode != OoOpcode::LoadUpperImmediate &&
                instruction.opcode != OoOpcode::AddUpperImmediate &&
                instruction.opcode != OoOpcode::Fence && instruction.opcode != OoOpcode::Ecall &&
                instruction.opcode != OoOpcode::Mret && instruction.opcode != OoOpcode::Illegal) {
                if (instruction.fp_source1) {
                    station.source1 = fp_rename_map_[instruction.rs1];
                    station.source1_ready = physical_fp_[station.source1].ready;
                    station.value1 = physical_fp_[station.source1].value;
                } else {
                    station.source1 = rename_map_[instruction.rs1];
                    station.source1_ready = physical_[station.source1].ready;
                    station.value1 = physical_[station.source1].value;
                }
            }
            const bool uses_second_source =
                instruction.opcode != OoOpcode::AddImmediate &&
                instruction.opcode != OoOpcode::AndImmediate &&
                instruction.opcode != OoOpcode::OrImmediate &&
                instruction.opcode != OoOpcode::XorImmediate &&
                instruction.opcode != OoOpcode::ShiftLeftImmediate &&
                instruction.opcode != OoOpcode::ShiftRightLogicalImmediate &&
                instruction.opcode != OoOpcode::ShiftRightArithmeticImmediate &&
                instruction.opcode != OoOpcode::SetLessThanImmediate &&
                instruction.opcode != OoOpcode::SetLessThanUnsignedImmediate &&
                instruction.opcode != OoOpcode::AddImmediateWord &&
                instruction.opcode != OoOpcode::ShiftLeftImmediateWord &&
                instruction.opcode != OoOpcode::ShiftRightLogicalImmediateWord &&
                instruction.opcode != OoOpcode::ShiftRightArithmeticImmediateWord &&
                instruction.opcode != OoOpcode::Load && instruction.opcode != OoOpcode::Vector && instruction.opcode != OoOpcode::Jump &&
                instruction.opcode != OoOpcode::LoadUpperImmediate &&
                instruction.opcode != OoOpcode::AddUpperImmediate &&
                instruction.opcode != OoOpcode::JumpAndLink && instruction.opcode != OoOpcode::JumpRegister &&
                instruction.opcode != OoOpcode::JumpRegisterAndLink && instruction.opcode != OoOpcode::Fence &&
                !csr_operation && instruction.opcode != OoOpcode::Ecall &&
                instruction.opcode != OoOpcode::Mret && instruction.opcode != OoOpcode::Illegal &&
                instruction.opcode != OoOpcode::FpClassS && instruction.opcode != OoOpcode::FpClassD &&
                instruction.opcode != OoOpcode::FpMoveToIntW && instruction.opcode != OoOpcode::FpMoveToIntD &&
                instruction.opcode != OoOpcode::FpMoveFromIntW && instruction.opcode != OoOpcode::FpMoveFromIntD &&
                instruction.opcode != OoOpcode::FpConvertToIntWS && instruction.opcode != OoOpcode::FpConvertToIntWUS &&
                instruction.opcode != OoOpcode::FpConvertToIntLS && instruction.opcode != OoOpcode::FpConvertToIntLUS &&
                instruction.opcode != OoOpcode::FpConvertToIntWD && instruction.opcode != OoOpcode::FpConvertToIntWUD &&
                instruction.opcode != OoOpcode::FpConvertToIntLD && instruction.opcode != OoOpcode::FpConvertToIntLUD &&
                instruction.opcode != OoOpcode::FpConvertFromIntSW && instruction.opcode != OoOpcode::FpConvertFromIntSWU &&
                instruction.opcode != OoOpcode::FpConvertFromIntSL && instruction.opcode != OoOpcode::FpConvertFromIntSLU &&
                instruction.opcode != OoOpcode::FpConvertFromIntDW && instruction.opcode != OoOpcode::FpConvertFromIntDWU &&
                instruction.opcode != OoOpcode::FpConvertFromIntDL && instruction.opcode != OoOpcode::FpConvertFromIntDLU &&
                instruction.opcode != OoOpcode::FpConvertSD && instruction.opcode != OoOpcode::FpConvertDS;
            if (uses_second_source) {
                if (instruction.fp_source2) {
                    station.source2 = fp_rename_map_[instruction.rs2];
                    station.source2_ready = physical_fp_[station.source2].ready;
                    station.value2 = physical_fp_[station.source2].value;
                } else {
                    station.source2 = rename_map_[instruction.rs2];
                    station.source2_ready = physical_[station.source2].ready;
                    station.value2 = physical_[station.source2].value;
                }
            }

            if (instruction.opcode == OoOpcode::Load || instruction.opcode == OoOpcode::Store) {
                if (!memory_) throw Error(ErrorCode::InvalidConfiguration, "OoO memory instruction has no memory");
                load_store_queue_.push_back({reorder.sequence, instruction.opcode == OoOpcode::Store,
                    false, 0, instruction.memory_width, 0, instruction.unsigned_load,
                    instruction.fp_destination});
                if (instruction.opcode == OoOpcode::Store) ++stats_.store_queue_entries;
            }
            const bool writes_rd = instruction.fp_destination || (instruction.vector_scalar_destination && instruction.rd != 0) ||
                (instruction.rd != 0 && instruction.opcode != OoOpcode::Vector &&
                 instruction.opcode != OoOpcode::Store &&
                 instruction.opcode != OoOpcode::Fence && instruction.opcode != OoOpcode::Ecall &&
                 instruction.opcode != OoOpcode::Mret && instruction.opcode != OoOpcode::Illegal);
            if (writes_rd) {
                reorder.architectural_destination = instruction.rd;
                if (instruction.fp_destination) {
                    reorder.old_physical = fp_rename_map_[instruction.rd];
                    reorder.new_physical = free_fp_physical_.front();
                    free_fp_physical_.pop_front();
                    fp_rename_map_[instruction.rd] = reorder.new_physical;
                    physical_fp_[reorder.new_physical] = {0, false};
                } else {
                    reorder.old_physical = rename_map_[instruction.rd];
                    reorder.new_physical = free_physical_.front();
                    free_physical_.pop_front();
                    rename_map_[instruction.rd] = reorder.new_physical;
                    physical_[reorder.new_physical] = {0, false};
                }
                station.destination = reorder.new_physical;
            }
        }

        rob_.push_back(reorder);
        if (!reorder.halt) stations_.push_back(station);
        else halt_dispatched_ = true;
        ++pc_;
        ++count;
        ++stats_.dispatched;
        if (instruction.opcode == OoOpcode::Vector || vector_csr_instruction) break;
    }
}

void OoOCore::issue() {
    std::size_t issued = 0;
    for (auto it = stations_.begin(); it != stations_.end() &&
         issued < config_.issue_width;) {
        if (!it->source1_ready || !it->source2_ready) { ++it; continue; }
        const auto system_instruction = [](OoOpcode opcode) {
            return opcode == OoOpcode::CsrReadWrite || opcode == OoOpcode::CsrReadSet ||
                opcode == OoOpcode::CsrReadClear || opcode == OoOpcode::CsrReadWriteImmediate ||
                opcode == OoOpcode::CsrReadSetImmediate || opcode == OoOpcode::CsrReadClearImmediate ||
                opcode == OoOpcode::Ecall || opcode == OoOpcode::Mret || opcode == OoOpcode::Illegal;
        };
        const auto system_rob = std::find_if(rob_.begin(), rob_.end(),
            [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
        if (system_rob != rob_.end()) {
            const bool older_system = std::any_of(rob_.begin(), system_rob,
                [&](const ReorderEntry& entry) { return system_instruction(entry.opcode); });
            if (older_system || (system_instruction(it->opcode) && system_rob != rob_.begin())) {
                ++it;
                continue;
            }
        }
        if ((it->opcode == OoOpcode::Load || it->opcode == OoOpcode::Store || it->opcode == OoOpcode::Fence) &&
            !memory_issue_allowed(*it)) { ++stats_.load_queue_stalls; ++it; continue; }
        const bool is_branch = it->opcode == OoOpcode::BranchEqual || it->opcode == OoOpcode::BranchNotEqual ||
            it->opcode == OoOpcode::BranchLessThan || it->opcode == OoOpcode::BranchGreaterEqual ||
            it->opcode == OoOpcode::BranchLessThanUnsigned ||
            it->opcode == OoOpcode::BranchGreaterEqualUnsigned || it->opcode == OoOpcode::Jump ||
            it->opcode == OoOpcode::JumpAndLink || it->opcode == OoOpcode::JumpRegister ||
            it->opcode == OoOpcode::JumpRegisterAndLink;
        if (is_branch) {
            const auto current = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (current == rob_.end())
                throw Error(ErrorCode::SimulationError, "OoO branch lost its ROB entry before issue");
            const bool older_branch_unresolved = std::any_of(rob_.begin(), current,
                [](const ReorderEntry& entry) { return entry.branch && !entry.complete; });
            if (older_branch_unresolved) { ++it; continue; }
        }
        if (system_instruction(it->opcode)) {
            auto entry = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& candidate) { return candidate.sequence == it->rob_index; });
            if (entry == rob_.end()) throw Error(ErrorCode::SimulationError, "OoO system instruction lost its ROB entry");
            entry->csr_source = it->value1;
            entry->complete = true;
            ++stats_.completed;
            it = stations_.erase(it);
            ++issued;
            ++stats_.issued;
            continue;
        }
        if (it->opcode == OoOpcode::Vector) {
            const auto current = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (current == rob_.end()) throw Error(ErrorCode::SimulationError, "OoO vector instruction lost its ROB entry");
            if (current != rob_.begin()) { ++it; continue; }
            executing_.push_back({*it, 1});
            it = stations_.erase(it);
            ++issued; ++stats_.issued;
            continue;
        }
        if (it->opcode == OoOpcode::Atomic) {
            auto rob_entry = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (rob_entry == rob_.end())
                throw Error(ErrorCode::SimulationError, "OoO atomic lost its ROB entry");
            // Atomics are serialized at the ROB head. The memory side effect is
            // deferred until retirement, so a squashed path cannot modify memory.
            if (rob_entry != rob_.begin()) { ++it; continue; }
            if (!coherent_)
                throw Error(ErrorCode::InvalidConfiguration,
                    "OoO RV64A instructions require a coherent-memory attachment");
            const address_t address = static_cast<address_t>(it->value1);
            const u8 width = rob_entry->memory_width;
            if ((address & static_cast<address_t>(width - 1U)) != 0) {
                rob_entry->fault = true;
                rob_entry->fault_cause = rob_entry->atomic_operation == 0b00010
                    ? OoOTrapCause::LoadAddressMisaligned
                    : OoOTrapCause::StoreAddressMisaligned;
                rob_entry->fault_value = address;
            }
            rob_entry->memory_address = address;
            rob_entry->store_value = it->value2;
            rob_entry->complete = true;
            ++stats_.completed;
            it = stations_.erase(it);
            ++issued;
            ++stats_.issued;
            continue;
        }
        if (it->opcode == OoOpcode::Load || it->opcode == OoOpcode::Store) {
            const auto queue = std::find_if(load_store_queue_.begin(), load_store_queue_.end(),
                [&](const LoadStoreEntry& entry) { return entry.sequence == it->rob_index; });
            if (queue == load_store_queue_.end()) throw Error(ErrorCode::SimulationError, "OoO LSQ entry missing");
            queue->address = static_cast<address_t>(it->value1 + static_cast<u64>(it->immediate));
            queue->address_ready = true;
            queue->data = it->value2;
            auto rob_entry = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (rob_entry == rob_.end()) throw Error(ErrorCode::SimulationError, "OoO memory ROB entry missing");
            rob_entry->memory_address = queue->address;
            if (queue->width > 1U &&
                (queue->address & static_cast<address_t>(queue->width - 1U)) != 0) {
                rob_entry->fault = true;
                rob_entry->fault_cause = queue->store
                    ? OoOTrapCause::StoreAddressMisaligned
                    : OoOTrapCause::LoadAddressMisaligned;
                rob_entry->fault_value = queue->address;
                rob_entry->complete = true;
                ++stats_.completed;
                it = stations_.erase(it);
                ++issued;
                ++stats_.issued;
                continue;
            }
            rob_entry->memory_width = queue->width;
            rob_entry->store_value = queue->data;
            if (it->opcode == OoOpcode::Load) {
                u64 value = 0;
                try {
                    value = execute_load(*it);
                } catch (const Error& error) {
                    if (error.code() != ErrorCode::OutOfBounds) throw;
                    rob_entry->fault = true;
                    rob_entry->fault_cause = OoOTrapCause::LoadAccessFault;
                    rob_entry->fault_value = queue->address;
                    rob_entry->complete = true;
                    ++stats_.completed;
                    it = stations_.erase(it);
                    ++issued;
                    ++stats_.issued;
                    continue;
                }
                u64 loaded_value = value;
                if (it->destination != no_register) {
                    if (it->destination_fp) {
                        if (queue->width == 4) loaded_value = FPU::box_single(static_cast<u32>(value));
                        physical_fp_[it->destination].value = loaded_value;
                        physical_fp_[it->destination].ready = true;
                    } else {
                        physical_[it->destination].value = loaded_value;
                        physical_[it->destination].ready = true;
                    }
                }
                rob_entry->result = loaded_value;
                rob_entry->complete = true;
                ++stats_.completed;
                wake_dependents(it->destination, it->destination_fp, loaded_value);
            } else {
                rob_entry->complete = true;
                ++stats_.completed;
            }
            it = stations_.erase(it);
            ++issued; ++stats_.issued;
            continue;
        }
        if (it->opcode == OoOpcode::Fence) {
            auto rob_entry = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (rob_entry != rob_.end()) rob_entry->complete = true;
            it = stations_.erase(it);
            ++issued; ++stats_.issued;
            continue;
        }
        executing_.push_back({*it, latency(it->opcode)});
        it = stations_.erase(it);
        ++issued;
        ++stats_.issued;
    }
}

bool OoOCore::memory_issue_allowed(const ReservationEntry& operation) const {
    const auto current = std::find_if(load_store_queue_.begin(), load_store_queue_.end(),
        [&](const LoadStoreEntry& entry) { return entry.sequence == operation.rob_index; });
    if (operation.opcode == OoOpcode::Fence) {
        const bool older_memory = std::any_of(load_store_queue_.begin(), load_store_queue_.end(),
            [&](const LoadStoreEntry& entry) { return entry.sequence < operation.rob_index; });
        const auto current_rob = std::find_if(rob_.begin(), rob_.end(),
            [&](const ReorderEntry& entry) { return entry.sequence == operation.rob_index; });
        const bool older_atomic = current_rob != rob_.end() &&
            std::any_of(rob_.begin(), current_rob,
                [](const ReorderEntry& entry) { return entry.atomic; });
        return !older_memory && !older_atomic;
    }
    if (current == load_store_queue_.end()) return false;
    const auto rob_current = std::find_if(rob_.begin(), rob_.end(),
        [&](const ReorderEntry& entry) { return entry.sequence == operation.rob_index; });
    if (rob_current != rob_.end() && std::any_of(rob_.begin(), rob_current,
        [](const ReorderEntry& entry) { return entry.atomic; })) return false;
    for (auto it = load_store_queue_.begin(); it != current; ++it) {
        if (!it->store) continue;
        if (!it->address_ready) return false;
        // Once an older store's address is known, any overlap can be
        // resolved by byte-wise forwarding at load execution. Waiting here
        // would unnecessarily serialize partial-overlap accesses and can
        // prevent the LSQ from modeling common store-to-load forwarding.
    }
    if (rob_current != rob_.end() && std::any_of(rob_.begin(), rob_current,
        [](const ReorderEntry& entry) { return entry.fence || entry.atomic; })) return false;
    return true;
}

u64 OoOCore::execute_load(const ReservationEntry& operation) {
    const auto current = std::find_if(load_store_queue_.begin(), load_store_queue_.end(),
        [&](const LoadStoreEntry& entry) { return entry.sequence == operation.rob_index; });
    if (current == load_store_queue_.end()) throw Error(ErrorCode::SimulationError, "OoO load missing LSQ entry");
    u64 raw = 0;
    switch (current->width) {
    case 1:
        raw = coherent_ ? coherent_->read8(core_id_, current->address)
                        : memory_->read8(current->address);
        break;
    case 2:
        raw = coherent_ ? coherent_->read16(core_id_, current->address)
                        : memory_->read16(current->address);
        break;
    case 4:
        raw = coherent_ ? coherent_->read32(core_id_, current->address)
                        : memory_->read32(current->address);
        break;
    case 8:
        raw = coherent_ ? coherent_->read64(core_id_, current->address)
                        : memory_->read64(current->address);
        break;
    default: throw Error(ErrorCode::SimulationError, "Invalid OoO load width");
    }

    // Overlay bytes from all older stores in program order. Later older
    // stores overwrite earlier ones, so the youngest matching store wins
    // independently for each byte of a partially-overlapping load.
    bool forwarded = false;
    const u64 load_begin = current->address;
    const u64 load_end = load_begin + current->width;
    for (auto it = load_store_queue_.begin(); it != current; ++it) {
        if (!it->store || !it->address_ready) continue;
        const u64 store_begin = it->address;
        const u64 store_end = store_begin + it->width;
        const u64 overlap_begin = std::max(load_begin, store_begin);
        const u64 overlap_end = std::min(load_end, store_end);
        for (u64 address = overlap_begin; address < overlap_end; ++address) {
            const unsigned store_shift = static_cast<unsigned>((address - store_begin) * 8U);
            const unsigned load_shift = static_cast<unsigned>((address - load_begin) * 8U);
            const u64 byte_value = (it->data >> store_shift) & 0xFFU;
            raw = (raw & ~(u64{0xFF} << load_shift)) | (byte_value << load_shift);
            forwarded = true;
        }
    }
    if (forwarded) ++stats_.load_forwardings;
    if (!current->unsigned_load) {
        if (current->width == 1) return static_cast<u64>(static_cast<i64>(static_cast<std::int8_t>(raw)));
        if (current->width == 2) return static_cast<u64>(static_cast<i64>(static_cast<std::int16_t>(raw)));
        if (current->width == 4) return static_cast<u64>(static_cast<i64>(static_cast<std::int32_t>(raw)));
    }
    return raw;
}

u64 OoOCore::execute_atomic(const ReorderEntry& entry) {
    if (!coherent_)
        throw Error(ErrorCode::InvalidConfiguration,
            "OoO RV64A instructions require a coherent-memory attachment");
    const std::size_t width = entry.memory_width;
    switch (entry.atomic_operation) {
    case 0b00010: { // LR.W / LR.D
        const u64 value = coherent_->load_reserved(core_id_, entry.memory_address, width);
        // RV64A defines every .W result as a sign-extended 32-bit value.
        return width == 4U
            ? static_cast<u64>(static_cast<i64>(static_cast<std::int32_t>(value)))
            : value;
    }
    case 0b00011: // SC.W / SC.D
        // SC returns an XLEN status code, not a sign-extended word.
        return coherent_->store_conditional(core_id_, entry.memory_address,
            entry.store_value, width);
    default: {
        using Atomic = memory::CoherentMemory::AtomicOp;
        Atomic operation{};
        switch (entry.atomic_operation) {
        case 0b00000: operation = Atomic::Add; break;
        case 0b00001: operation = Atomic::Swap; break;
        case 0b00100: operation = Atomic::Xor; break;
        case 0b01000: operation = Atomic::Or; break;
        case 0b01100: operation = Atomic::And; break;
        case 0b10000: operation = Atomic::Min; break;
        case 0b10100: operation = Atomic::Max; break;
        case 0b11000: operation = Atomic::MinUnsigned; break;
        case 0b11100: operation = Atomic::MaxUnsigned; break;
        default: throw Error(ErrorCode::InvalidInstruction, "Unsupported OoO AMO operation");
        }
        const u64 value = coherent_->atomic_rmw(core_id_, entry.memory_address,
            entry.store_value, width, operation);
        return width == 4U
            ? static_cast<u64>(static_cast<i64>(static_cast<std::int32_t>(value)))
            : value;
    }
    }
}

void OoOCore::commit_store(const ReorderEntry& entry) {
    if (!memory_) throw Error(ErrorCode::SimulationError, "OoO store has no memory");
    switch (entry.memory_width) {
    case 1:
        if (coherent_) coherent_->write8(core_id_, entry.memory_address, static_cast<u8>(entry.store_value));
        else memory_->write8(entry.memory_address, static_cast<u8>(entry.store_value));
        break;
    case 2:
        if (coherent_) coherent_->write16(core_id_, entry.memory_address, static_cast<u16>(entry.store_value));
        else memory_->write16(entry.memory_address, static_cast<u16>(entry.store_value));
        break;
    case 4:
        if (coherent_) coherent_->write32(core_id_, entry.memory_address, static_cast<u32>(entry.store_value));
        else memory_->write32(entry.memory_address, static_cast<u32>(entry.store_value));
        break;
    case 8:
        if (coherent_) coherent_->write64(core_id_, entry.memory_address, entry.store_value);
        else memory_->write64(entry.memory_address, entry.store_value);
        break;
    default: throw Error(ErrorCode::SimulationError, "Invalid OoO store width");
    }
}

u64 OoOCore::evaluate(OoOpcode opcode, u64 lhs, u64 rhs, i64 immediate, u8* fp_flags, u8 rounding_mode, u64 third) {
    const auto rm = static_cast<FpRoundingMode>(rounding_mode);
    const auto sign_extend_word = [](u32 value) -> u64 {
        return std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int32_t>(value)));
    };
    const auto high_unsigned = [](u64 a, u64 b) -> u64 {
        const u64 a0 = static_cast<u32>(a), a1 = a >> 32U;
        const u64 b0 = static_cast<u32>(b), b1 = b >> 32U;
        const u64 p0 = a0 * b0, p1 = a0 * b1, p2 = a1 * b0, p3 = a1 * b1;
        const u64 carry = (p0 >> 32U) + static_cast<u32>(p1) + static_cast<u32>(p2);
        return p3 + (p1 >> 32U) + (p2 >> 32U) + (carry >> 32U);
    };
    const auto fp_operation = [&]() {
        switch (opcode) {
        case OoOpcode::FpAddS: case OoOpcode::FpAddD: return FpOperation::Add;
        case OoOpcode::FpSubS: case OoOpcode::FpSubD: return FpOperation::Subtract;
        case OoOpcode::FpMulS: case OoOpcode::FpMulD: return FpOperation::Multiply;
        case OoOpcode::FpDivS: case OoOpcode::FpDivD: return FpOperation::Divide;
        case OoOpcode::FpMinS: case OoOpcode::FpMinD: return FpOperation::Minimum;
        case OoOpcode::FpMaxS: case OoOpcode::FpMaxD: return FpOperation::Maximum;
        case OoOpcode::FpSignInjectS: case OoOpcode::FpSignInjectD: return FpOperation::SignInject;
        case OoOpcode::FpSignInjectNegateS: case OoOpcode::FpSignInjectNegateD: return FpOperation::SignInjectNegate;
        case OoOpcode::FpSignInjectXorS: case OoOpcode::FpSignInjectXorD: return FpOperation::SignInjectXor;
        case OoOpcode::FpEqualS: case OoOpcode::FpEqualD: return FpOperation::Equal;
        case OoOpcode::FpLessS: case OoOpcode::FpLessD: return FpOperation::LessThan;
        case OoOpcode::FpLessEqualS: case OoOpcode::FpLessEqualD: return FpOperation::LessEqual;
        default: return FpOperation::Add;
        }
    };
    switch (opcode) {
    case OoOpcode::Add: return lhs + rhs;
    case OoOpcode::Sub: return lhs - rhs;
    case OoOpcode::Mul: return lhs * rhs;
    case OoOpcode::MulHighUnsigned: return high_unsigned(lhs, rhs);
    case OoOpcode::MulHigh: return high_unsigned(lhs, rhs) -
        ((lhs >> 63U) ? rhs : 0U) - ((rhs >> 63U) ? lhs : 0U);
    case OoOpcode::MulHighSignedUnsigned: return high_unsigned(lhs, rhs) -
        ((lhs >> 63U) ? rhs : 0U);
    case OoOpcode::MultiplyWord: return sign_extend_word(static_cast<u32>(lhs * rhs));
    case OoOpcode::DivUnsigned:
        return rhs == 0 ? std::numeric_limits<u64>::max() : lhs / rhs;
    case OoOpcode::Div: {
        const auto signed_lhs = std::bit_cast<std::int64_t>(lhs);
        const auto signed_rhs = std::bit_cast<std::int64_t>(rhs);
        if (rhs == 0) return std::numeric_limits<u64>::max();
        if (signed_lhs == std::numeric_limits<std::int64_t>::min() && signed_rhs == -1)
            return lhs; // RISC-V signed division overflow result.
        return std::bit_cast<u64>(signed_lhs / signed_rhs);
    }
    case OoOpcode::RemainderUnsigned: return rhs == 0 ? lhs : lhs % rhs;
    case OoOpcode::Remainder: {
        const auto a = std::bit_cast<std::int64_t>(lhs);
        const auto b = std::bit_cast<std::int64_t>(rhs);
        if (b == 0) return lhs;
        if (a == std::numeric_limits<std::int64_t>::min() && b == -1) return 0;
        return std::bit_cast<u64>(a % b);
    }
    case OoOpcode::AddWord: return sign_extend_word(static_cast<u32>(lhs + rhs));
    case OoOpcode::SubWord: return sign_extend_word(static_cast<u32>(lhs - rhs));
    case OoOpcode::ShiftLeftWord: return sign_extend_word(static_cast<u32>(lhs) << (rhs & 31U));
    case OoOpcode::ShiftRightLogicalWord: return sign_extend_word(static_cast<u32>(lhs) >> (rhs & 31U));
    case OoOpcode::ShiftRightArithmeticWord:
        return sign_extend_word(static_cast<u32>(std::bit_cast<std::int32_t>(static_cast<u32>(lhs)) >> (rhs & 31U)));
    case OoOpcode::DivideWord: {
        const auto a = std::bit_cast<std::int32_t>(static_cast<u32>(lhs));
        const auto b = std::bit_cast<std::int32_t>(static_cast<u32>(rhs));
        if (b == 0) return sign_extend_word(~u32{0});
        if (a == std::numeric_limits<std::int32_t>::min() && b == -1)
            return sign_extend_word(static_cast<u32>(a));
        return sign_extend_word(static_cast<u32>(a / b));
    }
    case OoOpcode::DivideWordUnsigned: {
        const u32 a = static_cast<u32>(lhs), b = static_cast<u32>(rhs);
        return sign_extend_word(b == 0 ? ~u32{0} : a / b);
    }
    case OoOpcode::RemainderWord: {
        const auto a = std::bit_cast<std::int32_t>(static_cast<u32>(lhs));
        const auto b = std::bit_cast<std::int32_t>(static_cast<u32>(rhs));
        if (b == 0) return sign_extend_word(static_cast<u32>(a));
        if (a == std::numeric_limits<std::int32_t>::min() && b == -1) return 0;
        return sign_extend_word(static_cast<u32>(a % b));
    }
    case OoOpcode::RemainderWordUnsigned: {
        const u32 a = static_cast<u32>(lhs), b = static_cast<u32>(rhs);
        return sign_extend_word(b == 0 ? a : a % b);
    }
    case OoOpcode::AddImmediateWord: return sign_extend_word(static_cast<u32>(lhs + static_cast<u64>(immediate)));
    case OoOpcode::ShiftLeftImmediateWord: return sign_extend_word(static_cast<u32>(lhs) << (static_cast<u64>(immediate) & 31U));
    case OoOpcode::ShiftRightLogicalImmediateWord: return sign_extend_word(static_cast<u32>(lhs) >> (static_cast<u64>(immediate) & 31U));
    case OoOpcode::ShiftRightArithmeticImmediateWord:
        return sign_extend_word(static_cast<u32>(std::bit_cast<std::int32_t>(static_cast<u32>(lhs)) >> (static_cast<u64>(immediate) & 31U)));
    case OoOpcode::LoadUpperImmediate: return static_cast<u64>(immediate);
    case OoOpcode::AddUpperImmediate: return static_cast<u64>(immediate);
    case OoOpcode::AddImmediate: return lhs + static_cast<u64>(immediate);
    case OoOpcode::AndImmediate: return lhs & static_cast<u64>(immediate);
    case OoOpcode::OrImmediate: return lhs | static_cast<u64>(immediate);
    case OoOpcode::XorImmediate: return lhs ^ static_cast<u64>(immediate);
    case OoOpcode::ShiftLeftImmediate: return lhs << (static_cast<u64>(immediate) & 63U);
    case OoOpcode::ShiftRightLogicalImmediate: return lhs >> (static_cast<u64>(immediate) & 63U);
    case OoOpcode::ShiftRightArithmeticImmediate:
        return std::bit_cast<u64>(std::bit_cast<i64>(lhs) >> (static_cast<u64>(immediate) & 63U));
    case OoOpcode::SetLessThanImmediate:
        return std::bit_cast<i64>(lhs) < immediate ? 1U : 0U;
    case OoOpcode::SetLessThanUnsignedImmediate:
        return lhs < static_cast<u64>(immediate) ? 1U : 0U;
    case OoOpcode::And: return lhs & rhs;
    case OoOpcode::Or: return lhs | rhs;
    case OoOpcode::Xor: return lhs ^ rhs;
    case OoOpcode::ShiftLeft: return lhs << (rhs & 63U);
    case OoOpcode::ShiftRightLogical: return lhs >> (rhs & 63U);
    case OoOpcode::ShiftRightArithmetic:
        return std::bit_cast<u64>(std::bit_cast<i64>(lhs) >> (rhs & 63U));
    case OoOpcode::SetLessThan: return std::bit_cast<i64>(lhs) < std::bit_cast<i64>(rhs) ? 1U : 0U;
    case OoOpcode::SetLessThanUnsigned: return lhs < rhs ? 1U : 0U;
    case OoOpcode::BranchEqual: return lhs == rhs ? 1U : 0U;
    case OoOpcode::BranchNotEqual: return lhs != rhs ? 1U : 0U;
    case OoOpcode::BranchLessThan: return std::bit_cast<i64>(lhs) < std::bit_cast<i64>(rhs) ? 1U : 0U;
    case OoOpcode::BranchGreaterEqual: return std::bit_cast<i64>(lhs) >= std::bit_cast<i64>(rhs) ? 1U : 0U;
    case OoOpcode::BranchLessThanUnsigned: return lhs < rhs ? 1U : 0U;
    case OoOpcode::BranchGreaterEqualUnsigned: return lhs >= rhs ? 1U : 0U;
    case OoOpcode::Jump: case OoOpcode::JumpAndLink:
    case OoOpcode::JumpRegister: case OoOpcode::JumpRegisterAndLink: return 1U;
    case OoOpcode::FpClassS: return FPU::classify(lhs, FpFormat::Binary32);
    case OoOpcode::FpClassD: return FPU::classify(lhs, FpFormat::Binary64);
    case OoOpcode::FpMoveToIntW: return sign_extend_word(static_cast<u32>(lhs));
    case OoOpcode::FpMoveToIntD: return lhs;
    case OoOpcode::FpMoveFromIntW: return FPU::box_single(static_cast<u32>(lhs));
    case OoOpcode::FpMoveFromIntD: return lhs;
    case OoOpcode::FpConvertToIntWS: case OoOpcode::FpConvertToIntWUS:
    case OoOpcode::FpConvertToIntLS: case OoOpcode::FpConvertToIntLUS:
    case OoOpcode::FpConvertToIntWD: case OoOpcode::FpConvertToIntWUD:
    case OoOpcode::FpConvertToIntLD: case OoOpcode::FpConvertToIntLUD: {
        const bool single = opcode == OoOpcode::FpConvertToIntWS ||
            opcode == OoOpcode::FpConvertToIntWUS || opcode == OoOpcode::FpConvertToIntLS ||
            opcode == OoOpcode::FpConvertToIntLUS;
        const bool unsigned_result = opcode == OoOpcode::FpConvertToIntWUS ||
            opcode == OoOpcode::FpConvertToIntLUS || opcode == OoOpcode::FpConvertToIntWUD ||
            opcode == OoOpcode::FpConvertToIntLUD;
        const unsigned width = (opcode == OoOpcode::FpConvertToIntWS ||
            opcode == OoOpcode::FpConvertToIntWUS || opcode == OoOpcode::FpConvertToIntWD ||
            opcode == OoOpcode::FpConvertToIntWUD) ? 32U : 64U;
        const FpResult converted = FPU::to_integer(lhs,
            single ? FpFormat::Binary32 : FpFormat::Binary64, unsigned_result, width, rm);
        if (fp_flags != nullptr) *fp_flags = converted.flags;
        return converted.value;
    }
    case OoOpcode::FpConvertFromIntSW: case OoOpcode::FpConvertFromIntSWU:
    case OoOpcode::FpConvertFromIntSL: case OoOpcode::FpConvertFromIntSLU:
    case OoOpcode::FpConvertFromIntDW: case OoOpcode::FpConvertFromIntDWU:
    case OoOpcode::FpConvertFromIntDL: case OoOpcode::FpConvertFromIntDLU: {
        const bool single = opcode == OoOpcode::FpConvertFromIntSW ||
            opcode == OoOpcode::FpConvertFromIntSWU || opcode == OoOpcode::FpConvertFromIntSL ||
            opcode == OoOpcode::FpConvertFromIntSLU;
        const bool unsigned_source = opcode == OoOpcode::FpConvertFromIntSWU ||
            opcode == OoOpcode::FpConvertFromIntSLU || opcode == OoOpcode::FpConvertFromIntDWU ||
            opcode == OoOpcode::FpConvertFromIntDLU;
        const unsigned width = (opcode == OoOpcode::FpConvertFromIntSW ||
            opcode == OoOpcode::FpConvertFromIntSWU || opcode == OoOpcode::FpConvertFromIntDW ||
            opcode == OoOpcode::FpConvertFromIntDWU) ? 32U : 64U;
        const FpResult converted = FPU::from_integer(lhs,
            single ? FpFormat::Binary32 : FpFormat::Binary64, unsigned_source, width, rm);
        if (fp_flags != nullptr) *fp_flags = converted.flags;
        return converted.value;
    }
    case OoOpcode::FpConvertSD: case OoOpcode::FpConvertDS: {
        const FpResult converted = FPU::convert_format(lhs,
            opcode == OoOpcode::FpConvertSD ? FpFormat::Binary64 : FpFormat::Binary32,
            opcode == OoOpcode::FpConvertSD ? FpFormat::Binary32 : FpFormat::Binary64, rm);
        if (fp_flags != nullptr) *fp_flags = converted.flags;
        return converted.value;
    }
    case OoOpcode::FpSqrtS: case OoOpcode::FpSqrtD: {
        const auto result = FPU::square_root(lhs,
            opcode == OoOpcode::FpSqrtS ? FpFormat::Binary32 : FpFormat::Binary64, rm);
        if (fp_flags != nullptr) *fp_flags = result.flags;
        return result.value;
    }
    case OoOpcode::FpFmaddS: case OoOpcode::FpFmsubS: case OoOpcode::FpFnmsubS: case OoOpcode::FpFnmaddS:
    case OoOpcode::FpFmaddD: case OoOpcode::FpFmsubD: case OoOpcode::FpFnmsubD: case OoOpcode::FpFnmaddD: {
        const bool single = opcode == OoOpcode::FpFmaddS || opcode == OoOpcode::FpFmsubS ||
            opcode == OoOpcode::FpFnmsubS || opcode == OoOpcode::FpFnmaddS;
        const bool negate_product = opcode == OoOpcode::FpFnmsubS || opcode == OoOpcode::FpFnmaddS ||
            opcode == OoOpcode::FpFnmsubD || opcode == OoOpcode::FpFnmaddD;
        const bool negate_addend = opcode == OoOpcode::FpFmsubS || opcode == OoOpcode::FpFnmaddS ||
            opcode == OoOpcode::FpFmsubD || opcode == OoOpcode::FpFnmaddD;
        const auto result = FPU::fused_multiply_add(lhs, rhs, third,
            single ? FpFormat::Binary32 : FpFormat::Binary64, rm,
            negate_product, negate_addend);
        if (fp_flags != nullptr) *fp_flags = result.flags;
        return result.value;
    }
    case OoOpcode::FpAddS: case OoOpcode::FpSubS: case OoOpcode::FpMulS:
    case OoOpcode::FpDivS: case OoOpcode::FpMinS: case OoOpcode::FpMaxS:
    case OoOpcode::FpSignInjectS: case OoOpcode::FpSignInjectNegateS:
    case OoOpcode::FpSignInjectXorS: case OoOpcode::FpEqualS:
    case OoOpcode::FpLessS: case OoOpcode::FpLessEqualS: {
        const FpResult result = FPU::execute_with_flags(fp_operation(), lhs, rhs, FpFormat::Binary32, rm);
        if (fp_flags != nullptr) *fp_flags = result.flags;
        return result.value;
    }
    case OoOpcode::FpAddD: case OoOpcode::FpSubD: case OoOpcode::FpMulD:
    case OoOpcode::FpDivD: case OoOpcode::FpMinD: case OoOpcode::FpMaxD:
    case OoOpcode::FpSignInjectD: case OoOpcode::FpSignInjectNegateD:
    case OoOpcode::FpSignInjectXorD: case OoOpcode::FpEqualD:
    case OoOpcode::FpLessD: case OoOpcode::FpLessEqualD: {
        const FpResult result = FPU::execute_with_flags(fp_operation(), lhs, rhs, FpFormat::Binary64, rm);
        if (fp_flags != nullptr) *fp_flags = result.flags;
        return result.value;
    }
    case OoOpcode::Load: case OoOpcode::Store: case OoOpcode::Fence:
    case OoOpcode::Atomic: case OoOpcode::CsrReadWrite: case OoOpcode::CsrReadSet:
    case OoOpcode::CsrReadClear: case OoOpcode::CsrReadWriteImmediate:
    case OoOpcode::CsrReadSetImmediate: case OoOpcode::CsrReadClearImmediate:
    case OoOpcode::Ecall: case OoOpcode::Mret: case OoOpcode::Illegal:
    case OoOpcode::Vector: case OoOpcode::Halt: return 0;
    }
    return 0;
}

void OoOCore::complete(const Executing& item) {
    u8 fp_flags = 0;
    auto entry = std::find_if(rob_.begin(), rob_.end(), [&](const ReorderEntry& e) {
        return e.sequence == item.operation.rob_index;
    });
    if (entry == rob_.end())
        throw Error(ErrorCode::SimulationError, "OoO completion lost its ROB entry");

    u64 result = 0;
    if (item.operation.opcode == OoOpcode::Vector) {
        const Instruction ins = Decoder{}.decode(entry->raw_instruction);
        address_t fault_address = static_cast<address_t>(item.operation.value1);
        try {
            result = execute_rvv_instruction(vector_unit_, ins, item.operation.value1,
                item.operation.value2, memory_, coherent_, core_id_, fault_address);
        } catch (const Error& error) {
            entry->fault = true;
            if (error.code() == ErrorCode::MemoryAlignmentError) {
                entry->fault_cause = is_vector_store_opcode(ins.opcode)
                    ? OoOTrapCause::StoreAddressMisaligned
                    : OoOTrapCause::LoadAddressMisaligned;
                entry->fault_value = fault_address;
            } else if (error.code() == ErrorCode::OutOfBounds ||
                       error.code() == ErrorCode::MemoryAccessViolation) {
                entry->fault_cause = is_vector_store_opcode(ins.opcode)
                    ? OoOTrapCause::StoreAccessFault : OoOTrapCause::LoadAccessFault;
                entry->fault_value = fault_address;
            } else {
                entry->fault_cause = OoOTrapCause::IllegalInstruction;
                entry->fault_value = entry->raw_instruction;
            }
        }
    } else {
        result = evaluate(item.operation.opcode, item.operation.value1,
            item.operation.value2, item.operation.immediate, &fp_flags,
            item.operation.rounding_mode, item.operation.link_value);
    }

    if (item.operation.opcode == OoOpcode::JumpAndLink ||
        item.operation.opcode == OoOpcode::JumpRegisterAndLink)
        result = item.operation.link_value;
    if (!entry->fault && item.operation.destination != no_register) {
        auto& destination = item.operation.destination_fp
            ? physical_fp_[item.operation.destination] : physical_[item.operation.destination];
        destination.value = result;
        destination.ready = true;
    }

    entry->result = result;
    entry->fp_flags = fp_flags;
    entry->complete = true;
    ++stats_.completed;
    if (entry->branch && result != 0 &&
        (!recovery_pending_ || entry->sequence < recovery_sequence_)) {
        u64 target_bytes = 0;
        std::optional<std::size_t> target_index;
        if (item.operation.opcode == OoOpcode::JumpRegister ||
            item.operation.opcode == OoOpcode::JumpRegisterAndLink) {
            target_bytes = (item.operation.value1 +
                static_cast<u64>(item.operation.immediate)) & ~u64{1};
            if (!ialign_16_ && (target_bytes & 2U) != 0) {
                entry->fault = true;
                entry->fault_cause = OoOTrapCause::InstructionAddressMisaligned;
                entry->fault_value = target_bytes;
                return;
            }
            target_index = instruction_index(target_bytes);
        } else if (item.operation.target_is_byte_address) {
            target_bytes = std::bit_cast<u64>(item.operation.immediate);
            const u64 alignment_mask = ialign_16_ ? 1U : 3U;
            if ((target_bytes & alignment_mask) != 0) {
                entry->fault = true;
                entry->fault_cause = OoOTrapCause::InstructionAddressMisaligned;
                entry->fault_value = target_bytes;
                return;
            }
            target_index = instruction_index(target_bytes);
        } else {
            if (item.operation.immediate < 0 ||
                static_cast<u64>(item.operation.immediate) >= program_.size()) {
                entry->fault = true;
                entry->fault_cause = OoOTrapCause::InstructionAccessFault;
                entry->fault_value = static_cast<u64>(item.operation.immediate);
                return;
            }
            target_index = static_cast<std::size_t>(item.operation.immediate);
            target_bytes = instruction_pc(*target_index);
        }
        if (!target_index) {
            entry->fault = true;
            entry->fault_cause = OoOTrapCause::InstructionAccessFault;
            entry->fault_value = target_bytes;
            return;
        }
        entry->next_pc = target_bytes;
        recovery_pending_ = true;
        recovery_sequence_ = entry->sequence;
        recovery_target_ = *target_index;
    }

    if (entry != rob_.begin() &&
        std::any_of(rob_.begin(), entry, [](const ReorderEntry& e) { return !e.complete; }))
        ++stats_.out_of_order_completions;

    if (!entry->fault)
        wake_dependents(item.operation.destination, item.operation.destination_fp, result);
}

void OoOCore::execute() {
    for (auto it = executing_.begin(); it != executing_.end();) {
        if (it->remaining > 0) --it->remaining;
        if (it->remaining == 0) {
            complete(*it);
            it = executing_.erase(it);
        } else ++it;
    }
}

void OoOCore::flush_speculation() {
    if (rob_.size() > 1) stats_.squashed_instructions += static_cast<u64>(rob_.size() - 1);
    rob_.clear();
    stations_.clear();
    executing_.clear();
    load_store_queue_.clear();
    retired_physical_.clear();
    retired_fp_physical_.clear();
    free_physical_.clear();
    free_fp_physical_.clear();
    rename_map_.fill(0);
    fp_rename_map_.fill(0);
    physical_.assign(config_.physical_registers, {});
    physical_fp_.assign(config_.physical_registers, {});
    physical_[0] = {0, true};
    for (std::size_t i = 1; i < architectural_registers; ++i) {
        rename_map_[i] = i;
        physical_[i] = {architectural_[i], true};
    }
    for (std::size_t i = 0; i < architectural_registers; ++i) {
        fp_rename_map_[i] = i;
        physical_fp_[i] = {architectural_fp_[i], true};
    }
    for (std::size_t i = architectural_registers; i < physical_.size(); ++i) {
        free_physical_.push_back(i);
        free_fp_physical_.push_back(i);
    }
    recovery_pending_ = false;
    recovery_sequence_ = recovery_target_ = 0;
    halt_dispatched_ = false;
}

void OoOCore::take_trap(const ReorderEntry& entry, OoOTrapCause cause, u64 value) {
    trap_ = {true, entry.pc, cause, value};
    TrapCause architectural_cause = TrapCause::IllegalInstruction;
    switch (cause) {
    case OoOTrapCause::InstructionAddressMisaligned: architectural_cause = TrapCause::InstructionAddressMisaligned; break;
    case OoOTrapCause::InstructionAccessFault: architectural_cause = TrapCause::InstructionAccessFault; break;
    case OoOTrapCause::IllegalInstruction: architectural_cause = TrapCause::IllegalInstruction; break;
    case OoOTrapCause::Breakpoint: architectural_cause = TrapCause::Breakpoint; break;
    case OoOTrapCause::LoadAddressMisaligned: architectural_cause = TrapCause::LoadAddressMisaligned; break;
    case OoOTrapCause::LoadAccessFault: architectural_cause = TrapCause::LoadAccessFault; break;
    case OoOTrapCause::StoreAddressMisaligned: architectural_cause = TrapCause::StoreAddressMisaligned; break;
    case OoOTrapCause::StoreAccessFault: architectural_cause = TrapCause::StoreAccessFault; break;
    case OoOTrapCause::EnvironmentCallFromUser: architectural_cause = TrapCause::EnvironmentCallFromUser; break;
    case OoOTrapCause::EnvironmentCallFromMachine: architectural_cause = TrapCause::EnvironmentCallFromMachine; break;
    }
    const address_t target = csrs_.enter_trap(architectural_cause, entry.pc, value);
    flush_speculation();
    const auto target_index = ((target & 1U) == 0 && (ialign_16_ || (target & 2U) == 0))
        ? instruction_index(target) : std::nullopt;
    if (!target_index) {
        pc_ = program_.size();
        architectural_pc_ = target;
        halted_ = true;
        return;
    }
    pc_ = *target_index;
    architectural_pc_ = target;
}

void OoOCore::retire() {
    std::size_t count = 0;
    while (!rob_.empty() && count < config_.commit_width && rob_.front().complete) {
        const auto entry = rob_.front();
        if (entry.fault) {
            take_trap(entry, entry.fault_cause, entry.fault_value);
            return;
        }
        if (entry.opcode == OoOpcode::Illegal) {
            take_trap(entry, OoOTrapCause::IllegalInstruction, entry.pc == std::numeric_limits<u64>::max() ? 0 :
                static_cast<u64>(entry.raw_instruction));
            return;
        }
        if (entry.opcode == OoOpcode::Ecall) {
            const auto cause = csrs_.privilege() == PrivilegeLevel::User
                ? OoOTrapCause::EnvironmentCallFromUser : OoOTrapCause::EnvironmentCallFromMachine;
            take_trap(entry, cause, 0);
            return;
        }
        if (entry.opcode == OoOpcode::Mret) {
            try {
                const u64 target = csrs_.read(CSRFile::MEPC);
                if ((target & 1U) != 0 || (!ialign_16_ && (target & 2U) != 0)) {
                    take_trap(entry, OoOTrapCause::InstructionAddressMisaligned, target);
                    return;
                }
                const auto return_index = ((target & 1U) == 0 && (ialign_16_ || (target & 2U) == 0))
                    ? instruction_index(target) : std::nullopt;
                (void)csrs_.return_from_trap();
                rob_.pop_front();
                ++stats_.retired;
                ++count;
                flush_speculation();
                if (!return_index) {
                    trap_ = {true, target, OoOTrapCause::InstructionAccessFault, target};
                    const address_t vector = csrs_.enter_trap(TrapCause::InstructionAccessFault, target, target);
                    const auto vector_index = ((vector & 1U) == 0 && (ialign_16_ || (vector & 2U) == 0))
                        ? instruction_index(vector) : std::nullopt;
                    if (!vector_index) {
                        halted_ = true; pc_ = program_.size(); architectural_pc_ = vector;
                    } else {
                        pc_ = *vector_index; architectural_pc_ = vector;
                    }
                } else {
                    pc_ = *return_index;
                    architectural_pc_ = target;
                }
                return;
            } catch (const Error&) {
                take_trap(entry, OoOTrapCause::IllegalInstruction, 0x30200073U);
                return;
            }
        }
        if (entry.opcode == OoOpcode::CsrReadWrite || entry.opcode == OoOpcode::CsrReadSet ||
            entry.opcode == OoOpcode::CsrReadClear || entry.opcode == OoOpcode::CsrReadWriteImmediate ||
            entry.opcode == OoOpcode::CsrReadSetImmediate || entry.opcode == OoOpcode::CsrReadClearImmediate) {
            try {
                const u16 address = entry.csr_address;
                const bool vector_csr = is_vector_csr(address);
                const u64 old_value = vector_csr ? vector_unit_.read_csr(address) : csrs_.read(address);
                const u64 source = entry.csr_source;
                u64 new_value = source;
                bool write_csr = true;
                switch (entry.opcode) {
                case OoOpcode::CsrReadWrite: case OoOpcode::CsrReadWriteImmediate: break;
                case OoOpcode::CsrReadSet: case OoOpcode::CsrReadSetImmediate:
                    new_value = old_value | source; write_csr = source != 0; break;
                case OoOpcode::CsrReadClear: case OoOpcode::CsrReadClearImmediate:
                    new_value = old_value & ~source; write_csr = source != 0; break;
                default: break;
                }
                if (write_csr) { if (vector_csr) vector_unit_.write_csr(address, new_value); else csrs_.write(address, new_value); }
                if (entry.new_physical != no_register) {
                    physical_[entry.new_physical].value = old_value;
                    physical_[entry.new_physical].ready = true;
                    wake_dependents(entry.new_physical, false, old_value);
                }
            } catch (const Error&) {
                const u32 raw = entry.raw_instruction;
                take_trap(entry, OoOTrapCause::IllegalInstruction, raw);
                return;
            }
        }
        if (entry.atomic) {
            try {
                const u64 value = execute_atomic(entry);
                if (entry.new_physical != no_register) {
                    physical_[entry.new_physical].value = value;
                    physical_[entry.new_physical].ready = true;
                    wake_dependents(entry.new_physical, false, value);
                }
            } catch (const Error& error) {
                if (error.code() != ErrorCode::OutOfBounds) throw;
                const bool load = entry.atomic_operation == 0b00010;
                take_trap(entry, load ? OoOTrapCause::LoadAccessFault : OoOTrapCause::StoreAccessFault,
                    entry.memory_address);
                return;
            }
        }
        if (entry.store) {
            try { commit_store(entry); }
            catch (const Error& error) {
                if (error.code() != ErrorCode::OutOfBounds) throw;
                take_trap(entry, OoOTrapCause::StoreAccessFault, entry.memory_address);
                return;
            }
        }
        rob_.pop_front();
        if (entry.fp_flags != 0)
            csrs_.write(CSRFile::FFLAGS, csrs_.read(CSRFile::FFLAGS) | entry.fp_flags);
        if (entry.memory_width != 0) {
            load_store_queue_.erase(std::remove_if(load_store_queue_.begin(), load_store_queue_.end(),
                [&](const LoadStoreEntry& item) { return item.sequence == entry.sequence; }), load_store_queue_.end());
            ++stats_.memory_operations_retired;
        }
        if (entry.halt) { halted_ = true; break; }
        if (entry.new_physical != no_register) {
            if (entry.destination_fp) {
                architectural_fp_[entry.architectural_destination] = physical_fp_[entry.new_physical].value;
                retired_fp_physical_.push_back(entry.old_physical);
            } else {
                architectural_[entry.architectural_destination] = physical_[entry.new_physical].value;
                if (entry.old_physical != 0) retired_physical_.push_back(entry.old_physical);
            }
        }
        architectural_pc_ = entry.next_pc;
        ++stats_.retired;
        ++count;
        u64 interrupt_cause = 0;
        if (!halted_ && csrs_.pending_interrupt(interrupt_cause)) {
            take_interrupt(interrupt_cause);
            return;
        }
    }
}

void OoOCore::wake_dependents(std::size_t physical, bool fp, u64 value) {
    if (physical == no_register) return;
    for (auto& station : stations_) {
        if (station.source1 == physical && station.source1_fp == fp) {
            station.value1 = value;
            station.source1_ready = true;
        }
        if (station.source2 == physical && station.source2_fp == fp) {
            station.value2 = value;
            station.source2_ready = true;
        }
    }
}

void OoOCore::reclaim_physical_registers() {
    for (auto it = retired_physical_.begin(); it != retired_physical_.end();) {
        const auto physical = *it;
        const bool referenced = std::any_of(stations_.begin(), stations_.end(),
            [physical](const ReservationEntry& station) {
                return (!station.source1_fp && station.source1 == physical) ||
                    (!station.source2_fp && station.source2 == physical);
            });
        if (!referenced) {
            free_physical_.push_back(physical);
            it = retired_physical_.erase(it);
        } else ++it;
    }
    for (auto it = retired_fp_physical_.begin(); it != retired_fp_physical_.end();) {
        const auto physical = *it;
        const bool referenced = std::any_of(stations_.begin(), stations_.end(),
            [physical](const ReservationEntry& station) {
                return (station.source1_fp && station.source1 == physical) ||
                    (station.source2_fp && station.source2 == physical);
            });
        if (!referenced) {
            free_fp_physical_.push_back(physical);
            it = retired_fp_physical_.erase(it);
        } else ++it;
    }
}

void OoOCore::recover_branch() {
    if (!recovery_pending_) return;
    auto branch = std::find_if(rob_.begin(), rob_.end(), [&](const ReorderEntry& entry) {
        return entry.sequence == recovery_sequence_;
    });
    if (branch == rob_.end())
        throw Error(ErrorCode::SimulationError, "OoO branch recovery lost its ROB entry");
    rename_map_ = branch->rename_checkpoint;
    fp_rename_map_ = branch->fp_rename_checkpoint;
    // Preserve the branch's own link destination while discarding younger
    // integer and floating-point rename mappings.
    if (branch->new_physical != no_register) {
        if (branch->destination_fp)
            fp_rename_map_[branch->architectural_destination] = branch->new_physical;
        else
            rename_map_[branch->architectural_destination] = branch->new_physical;
    }
    const auto first_younger = std::next(branch);
    for (auto it = first_younger; it != rob_.end(); ++it) {
        if (it->new_physical != no_register) {
            if (it->destination_fp) free_fp_physical_.push_back(it->new_physical);
            else free_physical_.push_back(it->new_physical);
        }
        ++stats_.squashed_instructions;
    }
    rob_.erase(first_younger, rob_.end());
    load_store_queue_.erase(std::remove_if(load_store_queue_.begin(), load_store_queue_.end(),
        [&](const LoadStoreEntry& entry) { return entry.sequence > recovery_sequence_; }), load_store_queue_.end());
    stations_.erase(std::remove_if(stations_.begin(), stations_.end(), [&](const ReservationEntry& station) {
        return station.rob_index > recovery_sequence_;
    }), stations_.end());
    executing_.erase(std::remove_if(executing_.begin(), executing_.end(), [&](const Executing& operation) {
        return operation.operation.rob_index > recovery_sequence_;
    }), executing_.end());
    pc_ = recovery_target_;
    halt_dispatched_ = false;
    ++stats_.branch_mispredictions;
    recovery_pending_ = false;
}

void OoOCore::take_interrupt(u64 cause) {
    const address_t fault_pc = static_cast<address_t>(architectural_pc_);
    const address_t target = csrs_.enter_interrupt(cause, fault_pc);
    OoOTrapCause trap_cause = OoOTrapCause::MachineExternalInterrupt;
    if (cause == 3) trap_cause = OoOTrapCause::MachineSoftwareInterrupt;
    else if (cause == 7) trap_cause = OoOTrapCause::MachineTimerInterrupt;
    trap_ = {true, fault_pc, trap_cause, 0, true, cause};
    flush_speculation();
    const auto target_index = (target & 1U) == 0 ? instruction_index(target) : std::nullopt;
    if (!target_index) {
        pc_ = program_.size();
        architectural_pc_ = target;
        halted_ = true;
    } else {
        pc_ = *target_index;
        architectural_pc_ = target;
    }
}

void OoOCore::tick() {
    if (halted_) return;
    ++stats_.cycles;
    csrs_.set_counters(stats_.cycles, stats_.retired);
    retire();
    if (halted_) return;
    // Sample pending interrupts at an empty-ROB boundary; retirement also
    // samples after each committed instruction to flush younger speculation.
    if (rob_.empty()) {
        u64 cause = 0;
        if (csrs_.pending_interrupt(cause)) {
            take_interrupt(cause);
            csrs_.set_counters(stats_.cycles, stats_.retired);
            return;
        }
    }
    execute();
    recover_branch();
    issue();
    reclaim_physical_registers();
    dispatch();
    csrs_.set_counters(stats_.cycles, stats_.retired);
    if (halted_) return;
    if (drained()) halted_ = true;
}

void OoOCore::run(cycle_t max_cycles) {
    cycle_t elapsed = 0;
    while (!halted_) {
        if (max_cycles != 0 && elapsed >= max_cycles)
            throw Error(ErrorCode::SimulationError, "Out-of-order core cycle limit exceeded");
        tick();
        ++elapsed;
    }
}

} // namespace rvlabs::cpu
