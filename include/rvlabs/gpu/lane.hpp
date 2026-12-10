#pragma once

#include "rvlabs/common/types.hpp"

namespace rvlabs::gpu {

struct Lane {
    u32 id = 0;

    bool active = true;

    u64 execution_mask = 0;

    u32 predicate = 0;

};

} // namespace rvlabs::gpu
