#pragma once

#include "rvlabs/common/types.hpp"

#include <array>
#include <cstddef>

namespace rvlabs::cpu {

class Registers {
public:
    static constexpr std::size_t COUNT = 32;

    Registers() = default;

    [[nodiscard]]
    u64 read(u8 index) const;

    void write(u8 index, u64 value);

    void reset() noexcept;

    [[nodiscard]]
    const std::array<u64, COUNT>& data() const noexcept {
        return registers_;
    }

private:
    std::array<u64, COUNT> registers_{};
};

} // namespace rvlabs::cpu
