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
    Halt
};

// A compact experimental SIMT instruction. All operations are 32-bit per lane.
struct Instruction {
    Opcode opcode = Opcode::Nop;
    u8 rd = 0;
    u8 rs1 = 0;
    u8 rs2 = 0;
    i32 immediate = 0;
};

} // namespace rvlabs::gpu
