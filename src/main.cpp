#include <iostream>
#include "rvlabs/common/config.hpp"
#include "rvlabs/common/constants.hpp"

int main() {
    using namespace rvlabs;
    std::cout
        << "RISC-V Labs\n"
        << "CPU: RV64I configuration, "
        << config::DEFAULT_CPU.register_count << " registers, "
        << config::DEFAULT_CPU.register_width << "-bit\n"
        << "GPU: " << config::DEFAULT_GPU.lane_width
        << "-bit lanes, " << config::DEFAULT_GPU.datapath_width
        << "-bit datapath, warp " << config::DEFAULT_GPU.warp_size << '\n'
        << "Reference clock: " << constants::DEFAULT_CLOCK_HZ << " Hz\n"
        << "Foundation build; execution models are under development.\n";
    return 0;
}
