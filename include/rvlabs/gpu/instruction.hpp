#pragma once

#include "rvlabs/common/types.hpp"

namespace rvlabs::gpu {

enum class Opcode : u8 {
    Nop,
    MoveImmediate,
    AddImmediate,
    Add,
    Subtract,
    Multiply,
    BitAnd,
    BitOr,
    BitXor,
    ShiftLeft,
    ShiftRightLogical,
    ShiftRightArithmetic,
    SetLessThanSigned,
    SetLessThanUnsigned,
    Load32,
    Store32,
    LoadVector128,
    StoreVector128,
    LoadShared32,
    StoreShared32,
    LoadSharedVector128,
    StoreSharedVector128,
    VectorAdd,
    VectorSubtract,
    VectorMultiply,
    VectorBitAnd,
    VectorBitOr,
    VectorBitXor,
    VectorShiftLeft,
    VectorShiftRightLogical,
    VectorShiftRightArithmetic,
    BranchIfZero,
    BranchIfNonZero,
    Jump,
    Halt
};

// A compact experimental SIMT instruction. Data operations are 32-bit per lane;
// memory operations use separate 64-bit lane address registers.
struct Instruction {
    Opcode opcode = Opcode::Nop;
    u8 rd = 0;
    u8 rs1 = 0;
    u8 rs2 = 0;
    i32 immediate = 0; // Memory offset or absolute program instruction index.
    u32 reconverge_pc = 0; // Required for a divergent conditional branch.
};

} // namespace rvlabs::gpu
