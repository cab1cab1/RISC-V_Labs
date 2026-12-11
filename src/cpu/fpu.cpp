#include "rvlabs/cpu/fpu.hpp"

#include <bit>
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
    case FpOperation::Add: return format == FpFormat::Binary32
        ? single_result(static_cast<float>(lhs + rhs)) : double_result(lhs + rhs);
    case FpOperation::Subtract: return format == FpFormat::Binary32
        ? single_result(static_cast<float>(lhs - rhs)) : double_result(lhs - rhs);
    case FpOperation::Multiply: return format == FpFormat::Binary32
        ? single_result(static_cast<float>(lhs * rhs)) : double_result(lhs * rhs);
    case FpOperation::Divide: return format == FpFormat::Binary32
        ? single_result(static_cast<float>(lhs / rhs)) : double_result(lhs / rhs);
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

u64 FPU::execute(FpOperation operation, u64 lhs, u64 rhs, FpFormat format) {
    if (format == FpFormat::Binary32) {
        const float a = std::bit_cast<float>(unbox_single(lhs));
        const float b = std::bit_cast<float>(unbox_single(rhs));
        return execute_value(operation, a, b, format);
    }
    const double a = std::bit_cast<double>(lhs);
    const double b = std::bit_cast<double>(rhs);
    return execute_value(operation, a, b, format);
}

} // namespace rvlabs::cpu
