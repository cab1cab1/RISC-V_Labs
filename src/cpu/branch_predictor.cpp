#include "rvlabs/cpu/branch_predictor.hpp"
#include "rvlabs/common/errors.hpp"

#include <bit>

namespace rvlabs::cpu {

BranchPredictor::BranchPredictor() : BranchPredictor(Config{}) {}

BranchPredictor::BranchPredictor(Config config) : config_(config) {
    if (config_.entries == 0 || !std::has_single_bit(config_.entries))
        throw Error(ErrorCode::InvalidConfiguration,
            "Branch predictor entry count must be a nonzero power of two");
    entries_.resize(config_.entries);
}

std::size_t BranchPredictor::index(address_t pc) const noexcept {
    return static_cast<std::size_t>((pc >> 2U) & (config_.entries - 1U));
}

BranchPrediction BranchPredictor::predict(address_t pc) {
    ++stats_.predictions;
    const Entry& entry = entries_[index(pc)];
    const bool target_valid = entry.valid && entry.tag == pc;
    bool taken = false;
    switch (config_.kind) {
    case PredictorKind::StaticNotTaken: taken = false; break;
    case PredictorKind::AlwaysTaken: taken = true; break;
    case PredictorKind::Bimodal: taken = entry.counter >= 2; break;
    }
    return {taken && target_valid, target_valid, entry.target};
}

void BranchPredictor::update(address_t pc, bool taken, address_t target, bool prediction_correct) {
    if (prediction_correct) ++stats_.correct;
    else ++stats_.incorrect;
    Entry& entry = entries_[index(pc)];
    if (!entry.valid || entry.tag != pc) {
        entry = {};
        entry.valid = true;
        entry.tag = pc;
        entry.counter = 1;
    }
    entry.target = target;
    if (taken) {
        if (entry.counter < 3) ++entry.counter;
    } else if (entry.counter > 0) {
        --entry.counter;
    }
}

void BranchPredictor::reset() noexcept {
    stats_ = {};
    for (auto& entry : entries_) entry = {};
}

} // namespace rvlabs::cpu
