#include "rvlabs/gpu/gpu.hpp"
#include <stdexcept>

namespace rvlabs::gpu {

Warp::Warp() {
    for (std::size_t index = 0; index < SIZE; ++index) {
        lanes_[index].id = static_cast<u32>(index);
        set_active(index, true);
    }
}

Lane& Warp::lane(std::size_t index) {
    if (index >= SIZE) throw std::out_of_range("Warp lane index out of range");
    return lanes_[index];
}

const Lane& Warp::lane(std::size_t index) const {
    if (index >= SIZE) throw std::out_of_range("Warp lane index out of range");
    return lanes_[index];
}

void Warp::set_active(std::size_t index, bool active) {
    if (index >= SIZE) throw std::out_of_range("Warp lane index out of range");
    lanes_[index].active = active;
    active_mask_.set(index, active);
}

bool Warp::complete() const noexcept {
    return active_mask_.none();
}

GPU::GPU(std::size_t warp_count) : warps_(warp_count) {
    reset();
}

void GPU::reset() {
    cycles_ = 0;
    for (auto& current_warp : warps_) {
        for (std::size_t lane_index = 0; lane_index < Warp::SIZE; ++lane_index) {
            current_warp.lane(lane_index).id = static_cast<u32>(lane_index);
            current_warp.set_active(lane_index, true);
        }
    }
}

void GPU::tick() {
    ++cycles_;
}

Warp& GPU::warp(std::size_t index) {
    return warps_.at(index);
}

const Warp& GPU::warp(std::size_t index) const {
    return warps_.at(index);
}

} // namespace rvlabs::gpu
