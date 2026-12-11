#pragma once

#include "rvlabs/common/types.hpp"

#include <cstddef>
#include <vector>

namespace rvlabs::cpu {

enum class PredictorKind : u8 { StaticNotTaken, AlwaysTaken, Bimodal };

struct BranchPrediction {
    bool taken = false;
    bool target_valid = false;
    address_t target = 0;
};

class BranchPredictor {
public:
    struct Config {
        PredictorKind kind = PredictorKind::Bimodal;
        std::size_t entries = 256;
    };

    struct Statistics {
        u64 predictions = 0;
        u64 correct = 0;
        u64 incorrect = 0;
        [[nodiscard]] double accuracy() const noexcept {
            return predictions == 0 ? 0.0 :
                static_cast<double>(correct) / static_cast<double>(predictions);
        }
    };

    BranchPredictor();
    explicit BranchPredictor(Config config);
    [[nodiscard]] BranchPrediction predict(address_t pc);
    void update(address_t pc, bool taken, address_t target, bool prediction_correct);
    void reset() noexcept;
    [[nodiscard]] const Statistics& statistics() const noexcept { return stats_; }
    [[nodiscard]] const Config& config() const noexcept { return config_; }

private:
    struct Entry {
        bool valid = false;
        address_t tag = 0;
        address_t target = 0;
        u8 counter = 1; // Weakly not taken.
    };

    Config config_;
    std::vector<Entry> entries_;
    Statistics stats_{};
    [[nodiscard]] std::size_t index(address_t pc) const noexcept;
};

} // namespace rvlabs::cpu
