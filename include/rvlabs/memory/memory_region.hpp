#pragma once

#include "rvlabs/common/types.hpp"

#include <cstddef>

namespace rvlabs::memory {

enum class MemoryPermission : u8 {
    None  = 0,
    Read  = 1 << 0,
    Write = 1 << 1,
    Execute = 1 << 2
};

struct MemoryRegion {
    address_t base = 0;
    std::size_t size = 0;

    MemoryPermission permissions = MemoryPermission::Read;

    [[nodiscard]]
    constexpr bool contains(address_t address) const noexcept {
        return address >= base && address - base < size;
    }
};

} // namespace rvlabs::memory
