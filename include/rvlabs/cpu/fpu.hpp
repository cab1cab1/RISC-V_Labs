#pragma once

#include "rvlabs/common/types.hpp"

namespace rvlabs::cpu {

enum class FpFormat { Binary32, Binary64 };
enum class FpRoundingMode : u8 { NearestEven = 0, TowardZero = 1, Down = 2, Up = 3, NearestMaxMagnitude = 4 };
struct FpResult {
    u64 value = 0;
    u8 flags = 0; // NV, DZ, OF, UF, NX in bits 4..0.
};

enum class FpOperation {
    Add, Subtract, Multiply, Divide,
    Minimum, Maximum,
    SignInject, SignInjectNegate, SignInjectXor,
    Equal, LessThan, LessEqual
};

// IEEE-754 arithmetic primitives for the forthcoming RV64F/RV64D execution
// path. Binary32 values use the RISC-V NaN-boxed representation in a 64-bit
// floating-point register.
class FPU {
public:
    [[nodiscard]] static constexpr u64 canonical_nan(FpFormat format) noexcept {
        return format == FpFormat::Binary32
            ? 0xFFFF'FFFF'7FC0'0000ULL
            : 0x7FF8'0000'0000'0000ULL;
    }

    [[nodiscard]] static constexpr u64 box_single(u32 bits) noexcept {
        return 0xFFFF'FFFF'0000'0000ULL | bits;
    }

    [[nodiscard]] static constexpr u32 unbox_single(u64 bits) noexcept {
        return (bits >> 32U) == 0xFFFF'FFFFU
            ? static_cast<u32>(bits)
            : 0x7FC0'0000U;
    }

    [[nodiscard]] static FpRoundingMode resolve_rounding_mode(u8 instruction_rm, u8 frm);

    [[nodiscard]] static u32 classify(u64 value, FpFormat format) noexcept;

    [[nodiscard]] static u64 execute(FpOperation operation, u64 lhs, u64 rhs,
                                     FpFormat format, FpRoundingMode rounding = FpRoundingMode::NearestEven);
    [[nodiscard]] static FpResult execute_with_flags(FpOperation operation, u64 lhs,
        u64 rhs, FpFormat format, FpRoundingMode rounding = FpRoundingMode::NearestEven);
    [[nodiscard]] static FpResult to_integer(u64 value, FpFormat format,
        bool unsigned_result, unsigned width, FpRoundingMode rounding = FpRoundingMode::NearestEven);
    [[nodiscard]] static FpResult from_integer(u64 value, FpFormat format,
        bool unsigned_source, unsigned width, FpRoundingMode rounding = FpRoundingMode::NearestEven);
    [[nodiscard]] static FpResult square_root(u64 value, FpFormat format, FpRoundingMode rounding = FpRoundingMode::NearestEven);
    [[nodiscard]] static FpResult fused_multiply_add(u64 lhs, u64 rhs, u64 addend, FpFormat format,
        FpRoundingMode rounding = FpRoundingMode::NearestEven, bool negate_product = false, bool negate_addend = false);
    [[nodiscard]] static FpResult convert_format(u64 value, FpFormat source,
        FpFormat destination, FpRoundingMode rounding = FpRoundingMode::NearestEven);
};

} // namespace rvlabs::cpu
