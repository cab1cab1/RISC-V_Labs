#pragma once

#include "rvlabs/cpu/instruction.hpp"

namespace rvlabs::cpu {

class Decoder {
public:
    [[nodiscard]]
    Instruction decode(u32 raw) const;
};

} // namespace rvlabs::cpu
