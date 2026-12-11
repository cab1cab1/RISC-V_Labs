#pragma once

#include "rvlabs/common/types.hpp"

#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rvlabs::simulation {

struct TraceEvent {
    cycle_t cycle = 0;
    std::string component;
    std::string event;
    u32 core = std::numeric_limits<u32>::max();
    u32 unit = std::numeric_limits<u32>::max();
    u64 pc = 0;
    u64 address = 0;
    u64 value = 0;
};

// Deterministic in-memory event trace with JSON Lines export.
// Events own their strings, so callers may safely pass temporary labels.
class TraceRecorder {
public:
    void record(TraceEvent event) { events_.push_back(std::move(event)); }
    void clear() noexcept { events_.clear(); }
    [[nodiscard]] const std::vector<TraceEvent>& events() const noexcept { return events_; }
    [[nodiscard]] bool empty() const noexcept { return events_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return events_.size(); }

    [[nodiscard]] std::string to_json_lines() const {
        std::ostringstream output;
        for (const auto& item : events_) {
            output << "{\"cycle\":" << item.cycle
                   << ",\"component\":\"" << escape(item.component)
                   << "\",\"event\":\"" << escape(item.event) << "\"";
            if (item.core != std::numeric_limits<u32>::max())
                output << ",\"core\":" << item.core;
            if (item.unit != std::numeric_limits<u32>::max())
                output << ",\"unit\":" << item.unit;
            output << ",\"pc\":" << item.pc
                   << ",\"address\":" << item.address
                   << ",\"value\":" << item.value << "}\n";
        }
        return output.str();
    }

private:
    std::vector<TraceEvent> events_;

    [[nodiscard]] static std::string escape(std::string_view input) {
        std::string output;
        output.reserve(input.size());
        constexpr char hex[] = "0123456789abcdef";
        for (const char raw_character : input) {
            const auto character = static_cast<unsigned char>(raw_character);
            switch (character) {
            case '"': output += "\\\""; break;
            case '\\': output += "\\\\"; break;
            case '\b': output += "\\b"; break;
            case '\f': output += "\\f"; break;
            case '\n': output += "\\n"; break;
            case '\r': output += "\\r"; break;
            case '\t': output += "\\t"; break;
            default:
                if (character < 0x20U) {
                    output += "\\u00";
                    output += hex[(character >> 4U) & 0x0FU];
                    output += hex[character & 0x0FU];
                } else {
                    output += static_cast<char>(character);
                }
            }
        }
        return output;
    }
};

// Lightweight deterministic profiler. Metric names are sorted in snapshots,
// which keeps reports stable across platforms and standard-library versions.
class Profiler {
public:
    void add(std::string_view metric, u64 amount = 1) {
        u64& counter = counters_[std::string(metric)];
        const u64 maximum = std::numeric_limits<u64>::max();
        counter = amount > maximum - counter ? maximum : counter + amount;
    }

    void set(std::string_view metric, u64 value) {
        counters_[std::string(metric)] = value;
    }

    [[nodiscard]] u64 get(std::string_view metric) const {
        const auto found = counters_.find(std::string(metric));
        return found == counters_.end() ? 0 : found->second;
    }

    [[nodiscard]] const std::map<std::string, u64>& snapshot() const noexcept {
        return counters_;
    }

    void reset() noexcept { counters_.clear(); }

private:
    std::map<std::string, u64> counters_;
};

} // namespace rvlabs::simulation
