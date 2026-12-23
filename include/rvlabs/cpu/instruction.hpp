#pragma once

#include "rvlabs/common/types.hpp"

namespace rvlabs::cpu {

enum class Opcode : u16 {
    Invalid,

    Lui,
    Auipc,
    Jal,
    Jalr,

    Beq,
    Bne,
    Blt,
    Bge,
    Bltu,
    Bgeu,

    Lb,
    Lh,
    Lw,
    Ld,
    Lbu,
    Lhu,
    Lwu,

    Sb,
    Sh,
    Sw,
    Sd,

    Addi,
    Slti,
    Sltiu,
    Xori,
    Ori,
    Andi,
    Slli,
    Srli,
    Srai,

    Add,
    Sub,
    Sll,
    Slt,
    Sltu,
    Xor,
    Srl,
    Sra,
    Or,
    And,

    Mul, Mulh, Mulhsu, Mulhu, Div, Divu, Rem, Remu,
    Mulw, Divw, Divuw, Remw, Remuw,
    Atomic,
    Flw, Fld, Fsw, Fsd,
    FaddS, FsubS, FmulS, FdivS, FsqrtS, FmaddS, FmsubS, FnmsubS, FnmaddS, FminS, FmaxS, FsgnjS, FsgnjnS, FsgnjxS, FeqS, FltS, FleS,
    FaddD, FsubD, FmulD, FdivD, FsqrtD, FmaddD, FmsubD, FnmsubD, FnmaddD, FminD, FmaxD, FsgnjD, FsgnjnD, FsgnjxD, FeqD, FltD, FleD,
    FclassS, FclassD, FmvXW, FmvXD, FmvWX, FmvDX,
    FcvtWS, FcvtWUS, FcvtLS, FcvtLUS, FcvtWD, FcvtWUD, FcvtLD, FcvtLUD,
    FcvtSW, FcvtSWU, FcvtSL, FcvtSLU, FcvtDW, FcvtDWU, FcvtDL, FcvtDLU,
    FcvtSD, FcvtDS,
    Vsetvli, Vsetivli, Vsetvl,
    VaddVV, VsubVV, VmulVV, VdivuVV, VdivVV, VremuVV, VremVV, VandVV, VorVV, VxorVV,
    VaddVX, VsubVX, VmulVX, VdivuVX, VdivVX, VremuVX, VremVX, VandVX, VorVX, VxorVX,
    VaddVI, VrsubVI, VandVI, VorVI, VxorVI,
    VminuVV, VminVV, VmaxuVV, VmaxVV,
    VminuVX, VminVX, VmaxuVX, VmaxVX,
    VshiftLeftVV, VshiftRightVV, VshiftRightArithmeticVV,
    VshiftLeftVX, VshiftRightVX, VshiftRightArithmeticVX,
    VshiftLeftVI, VshiftRightVI, VshiftRightArithmeticVI,
    VmseqVV, VmsneVV, VmsltuVV, VmsltVV, VmsleuVV, VmsleVV, VmsgtuVV, VmsgtVV,
    VmseqVX, VmsneVX, VmsltuVX, VmsltVX, VmsleuVX, VmsleVX, VmsgtuVX, VmsgtVX,
    VmseqVI, VmsneVI, VmsleuVI, VmsleVI, VmsgtuVI, VmsgtVI,
    VredsumVS, VredandVS, VredorVS, VredxorVS,
    VredminuVS, VredminVS, VredmaxuVS, VredmaxVS,
    VmandnotMM, VmandMM, VmorMM, VmxorMM,
    VmornotMM, VmnandMM, VmnorMM, VmxnorMM,
    VcpopM, VfirstM,
    VmsbfM, VmsofM, VmsifM, ViotaM, VidV,
    VrgatherVV, VrgatherVX, VrgatherVI,
    VslideUpVX, VslideDownVX, VslideUpVI, VslideDownVI,
    Vslide1UpVX, Vslide1DownVX, VcompressVM,
    Vle8, Vle16, Vle32, Vle64, Vse8, Vse16, Vse32, Vse64,
    Vle8Strided, Vle16Strided, Vle32Strided, Vle64Strided,
    Vse8Strided, Vse16Strided, Vse32Strided, Vse64Strided,
    Vle8IndexedUnordered, Vle16IndexedUnordered, Vle32IndexedUnordered, Vle64IndexedUnordered,
    Vle8IndexedOrdered, Vle16IndexedOrdered, Vle32IndexedOrdered, Vle64IndexedOrdered,
    VleMask, VseMask, VleWhole, VseWhole,
    Vle8FF, Vle16FF, Vle32FF, Vle64FF,
    Vse8IndexedUnordered, Vse16IndexedUnordered, Vse32IndexedUnordered, Vse64IndexedUnordered,
    Vse8IndexedOrdered, Vse16IndexedOrdered, Vse32IndexedOrdered, Vse64IndexedOrdered,

    Addiw,
    Slliw,
    Srliw,
    Sraiw,
    Addw,
    Subw,
    Sllw,
    Srlw,
    Sraw,

    Fence,
    Csrrw,
    Csrrs,
    Csrrc,
    Csrrwi,
    Csrrsi,
    Csrrci,
    Mret,
    Ecall,
    Ebreak
};

struct Instruction {
    u32 raw = 0;

    Opcode opcode = Opcode::Invalid;

    u8 rd = 0;
    u8 rs1 = 0;
    u8 rs2 = 0;

    i64 immediate = 0;

    u8 funct3 = 0;
    u8 funct7 = 0;

    [[nodiscard]]
    constexpr bool valid() const noexcept {
        return opcode != Opcode::Invalid;
    }
};

} // namespace rvlabs::cpu
