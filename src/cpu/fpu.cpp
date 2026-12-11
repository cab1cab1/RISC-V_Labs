#include "rvlabs/cpu/fpu.hpp"

#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace rvlabs::cpu {
namespace {
[[nodiscard]] u64 single_result(float value) noexcept {
    u32 bits = std::bit_cast<u32>(value);
    if (std::isnan(value)) bits = 0x7FC0'0000U;
    return FPU::box_single(bits);
}

[[nodiscard]] u64 double_result(double value) noexcept {
    u64 bits = std::bit_cast<u64>(value);
    if (std::isnan(value)) bits = 0x7FF8'0000'0000'0000ULL;
    return bits;
}

template <typename T>
[[nodiscard]] T minimum(T lhs, T rhs) noexcept {
    if (std::isnan(lhs)) return std::isnan(rhs) ? std::numeric_limits<T>::quiet_NaN() : rhs;
    if (std::isnan(rhs)) return lhs;
    if (lhs == T{0} && rhs == T{0})
        return std::signbit(lhs) || std::signbit(rhs) ? -T{0} : T{0};
    return lhs < rhs ? lhs : rhs;
}

template <typename T>
[[nodiscard]] T maximum(T lhs, T rhs) noexcept {
    if (std::isnan(lhs)) return std::isnan(rhs) ? std::numeric_limits<T>::quiet_NaN() : rhs;
    if (std::isnan(rhs)) return lhs;
    if (lhs == T{0} && rhs == T{0})
        return std::signbit(lhs) && std::signbit(rhs) ? -T{0} : T{0};
    return lhs > rhs ? lhs : rhs;
}

template <typename T>
[[nodiscard]] u64 execute_value(FpOperation operation, T lhs, T rhs, FpFormat format) {
    switch (operation) {
    case FpOperation::Add: { volatile T value = lhs + rhs; return format == FpFormat::Binary32
        ? single_result(static_cast<float>(value)) : double_result(static_cast<double>(value)); }
    case FpOperation::Subtract: { volatile T value = lhs - rhs; return format == FpFormat::Binary32
        ? single_result(static_cast<float>(value)) : double_result(static_cast<double>(value)); }
    case FpOperation::Multiply: { volatile T value = lhs * rhs; return format == FpFormat::Binary32
        ? single_result(static_cast<float>(value)) : double_result(static_cast<double>(value)); }
    case FpOperation::Divide: { volatile T value = lhs / rhs; return format == FpFormat::Binary32
        ? single_result(static_cast<float>(value)) : double_result(static_cast<double>(value)); }
    case FpOperation::Minimum: return format == FpFormat::Binary32
        ? single_result(static_cast<float>(minimum(lhs, rhs))) : double_result(minimum(lhs, rhs));
    case FpOperation::Maximum: return format == FpFormat::Binary32
        ? single_result(static_cast<float>(maximum(lhs, rhs))) : double_result(maximum(lhs, rhs));
    case FpOperation::SignInject:
    case FpOperation::SignInjectNegate:
    case FpOperation::SignInjectXor: {
        constexpr unsigned sign_bit = sizeof(T) * 8U - 1U;
        using Bits = std::conditional_t<sizeof(T) == 4, u32, u64>;
        const Bits a = std::bit_cast<Bits>(lhs);
        const Bits b = std::bit_cast<Bits>(rhs);
        const Bits sign = Bits{1} << sign_bit;
        Bits result = a & ~sign;
        if (operation == FpOperation::SignInject) result |= b & sign;
        else if (operation == FpOperation::SignInjectNegate) result |= (~b) & sign;
        else result |= (a ^ b) & sign;
        if constexpr (sizeof(T) == 4) return FPU::box_single(static_cast<u32>(result));
        else return static_cast<u64>(result);
    }
    case FpOperation::Equal: return !std::isnan(lhs) && !std::isnan(rhs) && lhs == rhs ? 1U : 0U;
    case FpOperation::LessThan: return !std::isnan(lhs) && !std::isnan(rhs) && lhs < rhs ? 1U : 0U;
    case FpOperation::LessEqual: return !std::isnan(lhs) && !std::isnan(rhs) && lhs <= rhs ? 1U : 0U;
    }
    return 0;
}
}

FpResult FPU::execute_with_flags(FpOperation operation, u64 lhs, u64 rhs, FpFormat format) {
    std::fenv_t previous_environment{};
    (void)std::fegetenv(&previous_environment);
    (void)std::feclearexcept(FE_ALL_EXCEPT);
    u64 value = 0;
    bool signaling_nan = false;
    bool any_nan = false;
    if (format == FpFormat::Binary32) {
        const u32 a_bits = unbox_single(lhs);
        const u32 b_bits = unbox_single(rhs);
        const float a = std::bit_cast<float>(a_bits);
        const float b = std::bit_cast<float>(b_bits);
        value = execute_value(operation, a, b, format);
        const auto is_nan = [](u32 bits) {
            return (bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0;
        };
        const auto is_snan = [](u32 bits) {
            return (bits & 0x7F800000U) == 0x7F800000U &&
                (bits & 0x007FFFFFU) != 0 && (bits & 0x00400000U) == 0;
        };
        any_nan = is_nan(a_bits) || is_nan(b_bits);
        signaling_nan = is_snan(a_bits) || is_snan(b_bits);
    } else {
        const double a = std::bit_cast<double>(lhs);
        const double b = std::bit_cast<double>(rhs);
        value = execute_value(operation, a, b, format);
        const auto is_nan = [](u64 bits) {
            return (bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
                (bits & 0x000FFFFFFFFFFFFFULL) != 0;
        };
        const auto is_snan = [](u64 bits) {
            return (bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
                (bits & 0x000FFFFFFFFFFFFFULL) != 0 &&
                (bits & 0x0008000000000000ULL) == 0;
        };
        any_nan = is_nan(lhs) || is_nan(rhs);
        signaling_nan = is_snan(lhs) || is_snan(rhs);
    }
    const int raised = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW |
        FE_UNDERFLOW | FE_INEXACT);
    (void)std::fesetenv(&previous_environment);
    u8 flags = 0;
    if ((raised & FE_INVALID) != 0) flags |= 0x10U;
    if ((raised & FE_DIVBYZERO) != 0) flags |= 0x08U;
    if ((raised & FE_OVERFLOW) != 0) flags |= 0x04U;
    if ((raised & FE_UNDERFLOW) != 0) flags |= 0x02U;
    if ((raised & FE_INEXACT) != 0) flags |= 0x01U;
    if ((operation == FpOperation::Equal && signaling_nan) ||
        ((operation == FpOperation::LessThan || operation == FpOperation::LessEqual) && any_nan) ||
        ((operation == FpOperation::Minimum || operation == FpOperation::Maximum) && signaling_nan))
        flags |= 0x10U;
    return {value, flags};
}

u32 FPU::classify(u64 value, FpFormat format) noexcept {
    bool sign = false;
    u64 exponent = 0;
    u64 fraction = 0;
    u64 exponent_mask = 0;
    u64 quiet_bit = 0;
    if (format == FpFormat::Binary32) {
        const u32 bits = unbox_single(value);
        sign = (bits >> 31U) != 0;
        exponent = (bits >> 23U) & 0xFFU;
        fraction = bits & 0x7FFFFFU;
        exponent_mask = 0xFFU;
        quiet_bit = 0x400000U;
    } else {
        sign = (value >> 63U) != 0;
        exponent = (value >> 52U) & 0x7FFU;
        fraction = value & 0x000FFFFFFFFFFFFFULL;
        exponent_mask = 0x7FFU;
        quiet_bit = 0x0008000000000000ULL;
    }
    unsigned category = 0;
    if (exponent == exponent_mask) {
        if (fraction == 0) category = sign ? 0U : 7U;
        else category = (fraction & quiet_bit) != 0 ? 9U : 8U;
    } else if (exponent == 0) {
        if (fraction == 0) category = sign ? 3U : 4U;
        else category = sign ? 2U : 5U;
    } else {
        category = sign ? 1U : 6U;
    }
    return u32{1} << category;
}

u64 FPU::execute(FpOperation operation, u64 lhs, u64 rhs, FpFormat format) {
    return execute_with_flags(operation, lhs, rhs, format).value;
}

} // namespace rvlabs::cpu
