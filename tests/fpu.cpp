#include "rvlabs/cpu/fpu.hpp"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAILED: " #expr << '\n'; ++failures; } } while (false)

int main() {
    using namespace rvlabs::cpu;
    using rvlabs::u32;
    using rvlabs::u64;
    int failures = 0;
    const u64 one_point_five = FPU::box_single(std::bit_cast<u32>(1.5F));
    const u64 two_point_two_five = FPU::box_single(std::bit_cast<u32>(2.25F));
    const u64 sum = FPU::execute(FpOperation::Add, one_point_five,
        two_point_two_five, FpFormat::Binary32);
    CHECK(std::bit_cast<float>(FPU::unbox_single(sum)) == 3.75F);

    const u64 product = FPU::execute(FpOperation::Multiply, one_point_five,
        two_point_two_five, FpFormat::Binary32);
    CHECK(std::bit_cast<float>(FPU::unbox_single(product)) == 3.375F);

    const u64 double_a = std::bit_cast<u64>(1.25);
    const u64 double_b = std::bit_cast<u64>(2.0);
    const u64 quotient = FPU::execute(FpOperation::Divide, double_a,
        double_b, FpFormat::Binary64);
    CHECK(std::bit_cast<double>(quotient) == 0.625);

    const u64 negative_zero = FPU::box_single(0x80000000U);
    const u64 positive_zero = FPU::box_single(0x00000000U);
    const u64 min_zero = FPU::execute(FpOperation::Minimum, negative_zero,
        positive_zero, FpFormat::Binary32);
    const u64 max_zero = FPU::execute(FpOperation::Maximum, negative_zero,
        positive_zero, FpFormat::Binary32);
    CHECK(FPU::unbox_single(min_zero) == 0x80000000U);
    CHECK(FPU::unbox_single(max_zero) == 0x00000000U);

    const u64 invalid_box = 0x000000003F800000ULL;
    CHECK(FPU::unbox_single(invalid_box) == 0x7FC00000U);
    const u64 nan = FPU::canonical_nan(FpFormat::Binary32);
    CHECK(FPU::execute(FpOperation::Equal, nan, one_point_five,
        FpFormat::Binary32) == 0);
    CHECK(FPU::execute(FpOperation::LessThan, nan, one_point_five,
        FpFormat::Binary32) == 0);
    CHECK(FPU::execute(FpOperation::Minimum, nan, one_point_five,
        FpFormat::Binary32) == one_point_five);
    CHECK(FPU::execute(FpOperation::Divide, 0, 0, FpFormat::Binary64) ==
        FPU::canonical_nan(FpFormat::Binary64));

    const u64 signed_result = FPU::execute(FpOperation::SignInjectNegate,
        one_point_five, two_point_two_five, FpFormat::Binary32);
    CHECK(FPU::unbox_single(signed_result) == (std::bit_cast<u32>(-1.5F)));

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
