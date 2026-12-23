#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/cpu/registers.hpp"
#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/cpu/rvv.hpp"

#include <array>
#include "rvlabs/cpu/csr.hpp"
#include "rvlabs/cpu/decoder.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/memory/coherence.hpp"

namespace rvlabs::cpu {

class CPU {
public:
    explicit CPU(memory::Memory& memory);
    CPU(memory::Memory& memory, memory::CoherentMemory& coherent, std::size_t core_id);

    void reset();
    void set_pc(address_t value) noexcept { pc_ = value; }

    void step();

    void run(cycle_t max_instructions = 0);

    [[nodiscard]]
    u64 pc() const noexcept {
        return pc_;
    }

    [[nodiscard]]
    bool halted() const noexcept {
        return halted_;
    }

    [[nodiscard]] CSRFile& csrs() noexcept { return csrs_; }
    [[nodiscard]] const CSRFile& csrs() const noexcept { return csrs_; }

    [[nodiscard]] u64 read_fp_register(u8 index) const;
    void write_fp_register(u8 index, u64 value);
    [[nodiscard]] const RVVUnit& vector_unit() const noexcept { return vector_unit_; }
    [[nodiscard]] RVVUnit& vector_unit() noexcept { return vector_unit_; }

    [[nodiscard]]
    const Registers& registers() const noexcept {
        return registers_;
    }

private:
    memory::Memory& memory_;
    memory::CoherentMemory* coherent_ = nullptr;
    std::size_t core_id_ = 0;

    Registers registers_{};
    std::array<u64, 32> fp_registers_{};
    RVVUnit vector_unit_{};
    CSRFile csrs_{};
    Decoder decoder_{};

    address_t pc_ = 0;
    bool halted_ = false;

    u64 instructions_executed_ = 0;
};

} // namespace rvlabs::cpu
