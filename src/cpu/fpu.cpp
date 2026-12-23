#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/common/errors.hpp"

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


[[nodiscard]] int host_rounding_mode(FpRoundingMode mode) noexcept {
    switch (mode) {
    case FpRoundingMode::TowardZero: return FE_TOWARDZERO;
    case FpRoundingMode::Down: return FE_DOWNWARD;
    case FpRoundingMode::Up: return FE_UPWARD;
    case FpRoundingMode::NearestEven:
    case FpRoundingMode::NearestMaxMagnitude: return FE_TONEAREST;
    }
    return FE_TONEAREST;
}
[[nodiscard]] long double round_integral(long double value, FpRoundingMode mode) {
    switch (mode) {
    case FpRoundingMode::NearestEven: {
        std::fenv_t env{}; (void)std::fegetenv(&env); (void)std::fesetround(FE_TONEAREST);
        const long double result = std::nearbyint(value); (void)std::fesetenv(&env); return result;
    }
    case FpRoundingMode::TowardZero: return std::trunc(value);
    case FpRoundingMode::Down: return std::floor(value);
    case FpRoundingMode::Up: return std::ceil(value);
    case FpRoundingMode::NearestMaxMagnitude:
        return std::copysign(std::floor(std::fabs(value) + 0.5L), value);
    }
    return value;
}
template <typename T>
[[nodiscard]] T nearest_cast(long double exact) {
    const int previous = std::fegetround();
    (void)std::fesetround(FE_TONEAREST);
    volatile T rounded = static_cast<T>(exact);
    (void)std::fesetround(previous);
    return rounded;
}
template <typename T>
[[nodiscard]] T round_rmm(long double exact) {
    if (!std::isfinite(exact)) return nearest_cast<T>(exact);
    const T nearest = nearest_cast<T>(exact);
    if (!std::isfinite(nearest)) return nearest;
    const T lower = std::nextafter(nearest, -std::numeric_limits<T>::infinity());
    const T upper = std::nextafter(nearest, std::numeric_limits<T>::infinity());
    if (std::isfinite(lower)) {
        const long double mid = (static_cast<long double>(lower) + static_cast<long double>(nearest)) / 2.0L;
        if (exact == mid) return std::fabs(static_cast<long double>(lower)) > std::fabs(static_cast<long double>(nearest)) ? lower : nearest;
    }
    if (std::isfinite(upper)) {
        const long double mid = (static_cast<long double>(nearest) + static_cast<long double>(upper)) / 2.0L;
        if (exact == mid) return std::fabs(static_cast<long double>(upper)) > std::fabs(static_cast<long double>(nearest)) ? upper : nearest;
    }
    return nearest;
}
// Detect exact fused-result midpoints without relying on extended long double
// precision (MSVC's long double is binary64). The binary64 path uses error-free
// transforms to retain the exact low-order residual.
template <typename T>
[[nodiscard]] bool fma_exact_midpoint(T a, T b, T c, T rounded) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
        !std::isfinite(rounded)) return false;
    const T direction = std::signbit(rounded)
        ? -std::numeric_limits<T>::infinity()
        : std::numeric_limits<T>::infinity();
    const T neighbor = std::nextafter(rounded, direction);
    if (!std::isfinite(neighbor)) return false;
    const T half_spacing = std::fabs(neighbor - rounded) / T{2};
    if (half_spacing == T{0}) return false;
    if constexpr (std::is_same_v<T, float>) {
        const long double exact = static_cast<long double>(a) *
            static_cast<long double>(b) + static_cast<long double>(c);
        const long double midpoint = static_cast<long double>(rounded) +
            (std::signbit(rounded) ? -1.0L : 1.0L) *
            static_cast<long double>(half_spacing);
        return exact == midpoint;
    } else {
        const double product = a * b;
        if (!std::isfinite(product)) return false;
        const double product_error = std::fma(a, b, -product);
        const double sum = product + c;
        if (!std::isfinite(sum)) return false;
        const double virtual_c = sum - product;
        const double sum_error = (product - (sum - virtual_c)) + (c - virtual_c);
        const double diff = sum - rounded;
        const double virtual_diff = diff - sum;
        const double diff_error = (sum - (diff - virtual_diff)) +
            (-rounded - virtual_diff);
        // Accumulate the exact expansion (diff, diff_error, sum_error,
        // product_error) into a normalized two-component representation.
        double hi = diff;
        double lo = diff_error;
        const auto add = [&hi, &lo](double x) {
            const double s = hi + x;
            const double z = s - hi;
            const double e = (hi - (s - z)) + (x - z) + lo;
            const double normalized = s + e;
            lo = e - (normalized - s);
            hi = normalized;
        };
        add(sum_error);
        add(product_error);
        const double wanted = std::signbit(rounded) ? -half_spacing : half_spacing;
        return hi == wanted && lo == 0.0;
    }
}

template <typename T>
[[nodiscard]] T round_directed(long double exact, FpRoundingMode mode) {
    if (mode == FpRoundingMode::NearestMaxMagnitude) return round_rmm<T>(exact);
    if (!std::isfinite(exact)) return nearest_cast<T>(exact);
    const T nearest = nearest_cast<T>(exact);
    if (!std::isfinite(nearest) || static_cast<long double>(nearest) == exact) return nearest;
    const T lower = std::nextafter(nearest, -std::numeric_limits<T>::infinity());
    const T upper = std::nextafter(nearest, std::numeric_limits<T>::infinity());
    switch (mode) {
    case FpRoundingMode::NearestEven: return nearest;
    case FpRoundingMode::TowardZero:
        if (exact > 0.0L && static_cast<long double>(nearest) > exact) return lower;
        if (exact < 0.0L && static_cast<long double>(nearest) < exact) return upper;
        return nearest;
    case FpRoundingMode::Down:
        return static_cast<long double>(nearest) > exact ? lower : nearest;
    case FpRoundingMode::Up:
        return static_cast<long double>(nearest) < exact ? upper : nearest;
    case FpRoundingMode::NearestMaxMagnitude: return round_rmm<T>(exact);
    }
    return nearest;
}
template <typename T>
[[nodiscard]] T rounded_binary(FpOperation op, T lhs, T rhs, FpRoundingMode mode) {
    if constexpr (std::is_same_v<T, double>) {
        const int previous_rounding = std::fegetround();
        (void)std::fesetround(FE_TONEAREST);
        volatile double rounded = 0.0;
        double residual = 0.0;
        switch (op) {
        case FpOperation::Add: {
            rounded = lhs + rhs;
            const double virtual_rhs = rounded - lhs;
            residual = (lhs - (rounded - virtual_rhs)) + (rhs - virtual_rhs);
            break;
        }
        case FpOperation::Subtract: {
            const double negative_rhs = -rhs;
            rounded = lhs + negative_rhs;
            const double virtual_rhs = rounded - lhs;
            residual = (lhs - (rounded - virtual_rhs)) + (negative_rhs - virtual_rhs);
            break;
        }
        case FpOperation::Multiply:
            rounded = lhs * rhs;
            residual = std::fma(lhs, rhs, -static_cast<double>(rounded));
            break;
        case FpOperation::Divide:
            rounded = lhs / rhs;
            residual = std::fma(-static_cast<double>(rounded), rhs, lhs) / rhs;
            break;
        default:
            (void)std::fesetround(previous_rounding);
            return lhs;
        }
        (void)std::fesetround(previous_rounding);
        const double nearest = rounded;
        if (std::isnan(nearest)) return nearest;
        if (!std::isfinite(nearest) && std::isfinite(lhs) && std::isfinite(rhs)) {
            const bool negative = std::signbit(nearest);
            const double infinity = std::copysign(std::numeric_limits<double>::infinity(), nearest);
            const double maximum = std::copysign(std::numeric_limits<double>::max(), nearest);
            switch (mode) {
            case FpRoundingMode::TowardZero: return maximum;
            case FpRoundingMode::Down: return negative ? infinity : maximum;
            case FpRoundingMode::Up: return negative ? maximum : infinity;
            case FpRoundingMode::NearestEven:
            case FpRoundingMode::NearestMaxMagnitude: return infinity;
            }
        }
        if (nearest == 0.0 && residual == 0.0 && lhs != 0.0 && rhs != 0.0 &&
            (op == FpOperation::Multiply || op == FpOperation::Divide)) {
            const bool negative = std::signbit(lhs) != std::signbit(rhs);
            const double minimum_subnormal = std::numeric_limits<double>::denorm_min();
            if (mode == FpRoundingMode::Up && !negative) return minimum_subnormal;
            if (mode == FpRoundingMode::Down && negative) return -minimum_subnormal;
            return nearest;
        }
        if (residual == 0.0 || !std::isfinite(nearest)) return nearest;
        const double neighbor = std::nextafter(nearest,
            residual > 0.0 ? std::numeric_limits<double>::infinity()
                           : -std::numeric_limits<double>::infinity());
        switch (mode) {
        case FpRoundingMode::NearestEven: return nearest;
        case FpRoundingMode::TowardZero: {
            const bool negative = std::signbit(nearest) ||
                (nearest == 0.0 && std::signbit(residual));
            if ((!negative && residual < 0.0) || (negative && residual > 0.0))
                return neighbor;
            return nearest;
        }
        case FpRoundingMode::Down: return residual < 0.0 ? neighbor : nearest;
        case FpRoundingMode::Up: return residual > 0.0 ? neighbor : nearest;
        case FpRoundingMode::NearestMaxMagnitude: {
            const double half_ulp = (neighbor - nearest) / 2.0;
            if (residual == half_ulp &&
                std::fabs(neighbor) > std::fabs(nearest)) return neighbor;
            return nearest;
        }
        }
        return nearest;
    } else {
        const long double a = static_cast<long double>(lhs), b = static_cast<long double>(rhs);
        long double exact = 0.0L;
        switch (op) {
        case FpOperation::Add: exact = a + b; break;
        case FpOperation::Subtract: exact = a - b; break;
        case FpOperation::Multiply: exact = a * b; break;
        case FpOperation::Divide: exact = a / b; break;
        default: return lhs;
        }
        return round_directed<T>(exact, mode);
    }
}

struct IntegerFloatResult { u64 bits = 0; bool inexact = false; };
[[nodiscard]] IntegerFloatResult integer_to_ieee(u64 magnitude, bool negative,
    unsigned precision, unsigned fraction_bits, unsigned exponent_bits,
    unsigned bias, FpRoundingMode mode) {
    const u64 sign = negative ? (u64{1} << (fraction_bits + exponent_bits)) : 0;
    if (magnitude == 0) return {sign, false};
    unsigned exponent = 63U - static_cast<unsigned>(std::countl_zero(magnitude));
    const unsigned shift = exponent + 1U > precision ? exponent + 1U - precision : 0U;
    u64 significand = shift == 0
        ? magnitude << (precision - 1U - exponent)
        : magnitude >> shift;
    const u64 remainder = shift == 0 ? 0 : magnitude & ((u64{1} << shift) - 1U);
    bool increment = false;
    if (remainder != 0) {
        const u64 halfway = u64{1} << (shift - 1U);
        switch (mode) {
        case FpRoundingMode::NearestEven: increment = remainder > halfway || (remainder == halfway && (significand & 1U)); break;
        case FpRoundingMode::TowardZero: break;
        case FpRoundingMode::Down: increment = negative; break;
        case FpRoundingMode::Up: increment = !negative; break;
        case FpRoundingMode::NearestMaxMagnitude: increment = remainder >= halfway; break;
        }
    }
    if (increment) {
        ++significand;
        if (significand == (u64{1} << precision)) { significand >>= 1U; ++exponent; }
    }
    const u64 fraction_mask = (u64{1} << fraction_bits) - 1U;
    return {sign | (static_cast<u64>(exponent + bias) << fraction_bits) | (significand & fraction_mask), remainder != 0};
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
[[nodiscard]] u64 execute_value(FpOperation operation, T lhs, T rhs, FpFormat format, FpRoundingMode rounding) {
    switch (operation) {
    case FpOperation::Add: { const T value = rounded_binary(operation, lhs, rhs, rounding); return format == FpFormat::Binary32 ? single_result(static_cast<float>(value)) : double_result(static_cast<double>(value)); }
    case FpOperation::Subtract: { const T value = rounded_binary(operation, lhs, rhs, rounding); return format == FpFormat::Binary32 ? single_result(static_cast<float>(value)) : double_result(static_cast<double>(value)); }
    case FpOperation::Multiply: { const T value = rounded_binary(operation, lhs, rhs, rounding); return format == FpFormat::Binary32 ? single_result(static_cast<float>(value)) : double_result(static_cast<double>(value)); }
    case FpOperation::Divide: { const T value = rounded_binary(operation, lhs, rhs, rounding); return format == FpFormat::Binary32 ? single_result(static_cast<float>(value)) : double_result(static_cast<double>(value)); }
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


u8 map_host_fp_flags(int raised) noexcept {
    u8 flags = 0;
    if ((raised & FE_INVALID) != 0) flags |= 0x10U;
    if ((raised & FE_DIVBYZERO) != 0) flags |= 0x08U;
    if ((raised & FE_OVERFLOW) != 0) flags |= 0x04U;
    if ((raised & FE_UNDERFLOW) != 0) flags |= 0x02U;
    if ((raised & FE_INEXACT) != 0) flags |= 0x01U;
    return flags;
}

u64 sign_extend_32(u32 value) noexcept {
    return std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int32_t>(value)));
}

FpRoundingMode FPU::resolve_rounding_mode(u8 instruction_rm, u8 frm) {
    const u8 selected = instruction_rm == 7U ? frm : instruction_rm;
    if (selected > 4U) throw Error(ErrorCode::IllegalOperation, "Reserved RISC-V floating-point rounding mode");
    return static_cast<FpRoundingMode>(selected);
}

FpResult FPU::execute_with_flags(FpOperation operation, u64 lhs, u64 rhs, FpFormat format, FpRoundingMode rounding) {
    std::fenv_t previous_environment{};
    (void)std::fegetenv(&previous_environment);
    (void)std::fesetround(host_rounding_mode(rounding));
    (void)std::feclearexcept(FE_ALL_EXCEPT);
    u64 value = 0;
    bool signaling_nan = false;
    bool any_nan = false;
    if (format == FpFormat::Binary32) {
        const u32 a_bits = unbox_single(lhs);
        const u32 b_bits = unbox_single(rhs);
        const float a = std::bit_cast<float>(a_bits);
        const float b = std::bit_cast<float>(b_bits);
        value = execute_value(operation, a, b, format, rounding);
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
        value = execute_value(operation, a, b, format, rounding);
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


FpResult FPU::to_integer(u64 value, FpFormat format, bool unsigned_result, unsigned width, FpRoundingMode rounding) {
    if (width != 32 && width != 64)
        throw Error(ErrorCode::InvalidConfiguration, "FP integer conversion width must be 32 or 64");
    const long double input = format == FpFormat::Binary32
        ? static_cast<long double>(std::bit_cast<float>(unbox_single(value)))
        : static_cast<long double>(std::bit_cast<double>(value));
    const auto saturated = [&](bool negative) -> u64 {
        if (unsigned_result) {
            if (negative) return 0;
            return width == 32 ? sign_extend_32(0xFFFFFFFFU) : UINT64_MAX;
        }
        if (width == 32) return sign_extend_32(negative ? 0x80000000U : 0x7FFFFFFFU);
        return negative ? (u64{1} << 63U) : static_cast<u64>(INT64_MAX);
    };
    if (std::isnan(input)) return {saturated(false), 0x10U};
    if (std::isinf(input)) return {saturated(std::signbit(input)), 0x10U};

    const long double rounded = round_integral(input, rounding);
    const long double upper = std::ldexp(1.0L, static_cast<int>(width) -
        (unsigned_result ? 0 : 1));
    const long double lower = unsigned_result ? 0.0L : -upper;
    if (rounded < lower) return {saturated(true), 0x10U};
    if (rounded >= upper) return {saturated(false), 0x10U};
    const u8 flags = rounded != input ? 0x01U : 0U;
    if (unsigned_result) {
        if (width == 32) return {sign_extend_32(static_cast<u32>(rounded)), flags};
        return {static_cast<u64>(rounded), flags};
    }
    if (width == 32) {
        const auto result = static_cast<std::int32_t>(rounded);
        return {sign_extend_32(std::bit_cast<u32>(result)), flags};
    }
    const auto result = static_cast<std::int64_t>(rounded);
    return {std::bit_cast<u64>(result), flags};
}

FpResult FPU::from_integer(u64 value, FpFormat format, bool unsigned_source,
                            unsigned width, FpRoundingMode rounding) {
    if (width != 32 && width != 64)
        throw Error(ErrorCode::InvalidConfiguration, "FP integer conversion width must be 32 or 64");
    u64 magnitude = 0; bool negative = false;
    if (unsigned_source) magnitude = width == 32 ? static_cast<u64>(static_cast<u32>(value)) : value;
    else {
        const i64 integer = width == 32
            ? static_cast<i64>(std::bit_cast<std::int32_t>(static_cast<u32>(value)))
            : std::bit_cast<std::int64_t>(value);
        negative = integer < 0;
        magnitude = negative ? (u64{0} - static_cast<u64>(integer)) : static_cast<u64>(integer);
    }
    const auto converted = format == FpFormat::Binary32
        ? integer_to_ieee(magnitude, negative, 24U, 23U, 8U, 127U, rounding)
        : integer_to_ieee(magnitude, negative, 53U, 52U, 11U, 1023U, rounding);
    return {format == FpFormat::Binary32 ? box_single(static_cast<u32>(converted.bits)) : converted.bits,
            static_cast<u8>(converted.inexact ? 0x01U : 0U)};
}

FpResult FPU::convert_format(u64 value, FpFormat source, FpFormat destination, FpRoundingMode rounding) {
    if (source == destination) return {value, 0};
    if (source == FpFormat::Binary32 && destination == FpFormat::Binary64) {
        const u32 bits = unbox_single(value);
        const bool nan = (bits & 0x7F800000U) == 0x7F800000U &&
            (bits & 0x007FFFFFU) != 0;
        if (nan) {
            const bool signaling = (bits & 0x00400000U) == 0;
            return {canonical_nan(FpFormat::Binary64),
                static_cast<u8>(signaling ? 0x10U : 0U)};
        }
        const float input = std::bit_cast<float>(bits);
        return {std::bit_cast<u64>(static_cast<double>(input)), 0};
    }

    const bool nan = (value & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
        (value & 0x000FFFFFFFFFFFFFULL) != 0;
    if (nan) {
        const bool signaling = (value & 0x0008000000000000ULL) == 0;
        return {canonical_nan(FpFormat::Binary32),
            static_cast<u8>(signaling ? 0x10U : 0U)};
    }

    const double input = std::bit_cast<double>(value);
    std::fenv_t environment{};
    (void)std::fegetenv(&environment);
    (void)std::fesetround(FE_TONEAREST);
    (void)std::feclearexcept(FE_ALL_EXCEPT);
    volatile float converted = round_directed<float>(static_cast<long double>(input), rounding);
    const u64 result = box_single(std::bit_cast<u32>(static_cast<float>(converted)));
    const int raised = std::fetestexcept(FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT);
    (void)std::fesetenv(&environment);
    u8 flags = map_host_fp_flags(raised);
    if (static_cast<double>(std::bit_cast<float>(unbox_single(result))) != input)
        flags |= 0x01U;
    return {result, flags};
}


FpResult FPU::square_root(u64 value, FpFormat format, FpRoundingMode rounding) {
    std::fenv_t environment{};
    (void)std::fegetenv(&environment);
    (void)std::fesetround(host_rounding_mode(rounding));
    (void)std::feclearexcept(FE_ALL_EXCEPT);
    u64 result = 0;
    if (format == FpFormat::Binary32) {
        const float input = std::bit_cast<float>(unbox_single(value));
        const float output = std::sqrt(input);
        result = box_single(std::isnan(output) ? 0x7FC00000U : std::bit_cast<u32>(output));
    } else {
        const double input = std::bit_cast<double>(value);
        const double output = std::sqrt(input);
        result = std::isnan(output) ? canonical_nan(format) : std::bit_cast<u64>(output);
    }
    const u8 flags = map_host_fp_flags(std::fetestexcept(FE_INVALID | FE_DIVBYZERO |
        FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT));
    (void)std::fesetenv(&environment);
    return {result, flags};
}

FpResult FPU::fused_multiply_add(u64 lhs, u64 rhs, u64 addend, FpFormat format,
    FpRoundingMode rounding, bool negate_product, bool negate_addend) {
    std::fenv_t environment{};
    (void)std::fegetenv(&environment);
    (void)std::fesetround(host_rounding_mode(rounding));
    (void)std::feclearexcept(FE_ALL_EXCEPT);
    u64 result = 0;
    if (format == FpFormat::Binary32) {
        float a = std::bit_cast<float>(unbox_single(lhs));
        float b = std::bit_cast<float>(unbox_single(rhs));
        float c = std::bit_cast<float>(unbox_single(addend));
        if (negate_product) a = -a;
        if (negate_addend) c = -c;
        float output = std::fma(a, b, c);
        if (rounding == FpRoundingMode::NearestMaxMagnitude &&
            fma_exact_midpoint(a, b, c, output)) {
            const float away = std::nextafter(output, std::signbit(output)
                ? -std::numeric_limits<float>::infinity()
                : std::numeric_limits<float>::infinity());
            if (std::fabs(away) > std::fabs(output)) output = away;
        }
        result = std::isnan(output) ? canonical_nan(format) : box_single(std::bit_cast<u32>(output));
    } else {
        double a = std::bit_cast<double>(lhs);
        double b = std::bit_cast<double>(rhs);
        double c = std::bit_cast<double>(addend);
        if (negate_product) a = -a;
        if (negate_addend) c = -c;
        double output = std::fma(a, b, c);
        if (rounding == FpRoundingMode::NearestMaxMagnitude &&
            fma_exact_midpoint(a, b, c, output)) {
            const double away = std::nextafter(output, std::signbit(output)
                ? -std::numeric_limits<double>::infinity()
                : std::numeric_limits<double>::infinity());
            if (std::fabs(away) > std::fabs(output)) output = away;
        }
        result = std::isnan(output) ? canonical_nan(format) : std::bit_cast<u64>(output);
    }
    const u8 flags = map_host_fp_flags(std::fetestexcept(FE_INVALID | FE_DIVBYZERO |
        FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT));
    (void)std::fesetenv(&environment);
    return {result, flags};
}

u64 FPU::execute(FpOperation operation, u64 lhs, u64 rhs, FpFormat format, FpRoundingMode rounding) {
    return execute_with_flags(operation, lhs, rhs, format, rounding).value;
}

} // namespace rvlabs::cpu
