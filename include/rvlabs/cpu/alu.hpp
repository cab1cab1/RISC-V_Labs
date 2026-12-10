#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/cpu/instruction.hpp"

namespace rvlabs::cpu {

class ALU {
public:
    [[nodiscard]]
    static u64 execute(
        Opcode operation,
        u64 lhs,
        u64 rhs
    );
};

} // namespace rvlabs::cpu
