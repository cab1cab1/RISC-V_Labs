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
    cycle_t duration = 0;
};

// Deterministic in-memory event trace with JSON Lines and Chrome Trace Event
// exports. Chrome timestamps intentionally remain in simulator cycles.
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
                   << ",\"value\":" << item.value;
            if (item.duration != 0) output << ",\"duration\":" << item.duration;
            output << "}\n";
        }
        return output.str();
    }

    // Chrome Trace Event instant and complete-duration records can be opened in
    // Perfetto, chrome://tracing, or the repository's offline trace viewer.
    // Timestamps and durations are simulator cycles, not wall-clock time.
    [[nodiscard]] std::string to_chrome_trace_json() const {
        std::ostringstream output;
        output << "{\"traceEvents\":[";
        bool first = true;
        for (const auto& item : events_) {
            if (!first) output << ',';
            first = false;
            const u32 process = item.core == std::numeric_limits<u32>::max() ? 0U : item.core;
            const u32 thread = item.unit == std::numeric_limits<u32>::max() ? 0U : item.unit;
            output << "{\"name\":\"" << escape(item.event)
                   << "\",\"cat\":\"" << escape(item.component)
                   << "\",\"ph\":\"" << (item.duration == 0 ? "i" : "X") << "\"";
            if (item.duration == 0) output << ",\"s\":\"t\"";
            output << ",\"ts\":" << item.cycle;
            if (item.duration != 0) output << ",\"dur\":" << item.duration;
            output << ",\"pid\":" << process
                   << ",\"tid\":" << thread
                   << ",\"args\":{\"pc\":" << item.pc
                   << ",\"address\":" << item.address
                   << ",\"value\":" << item.value << "}}";
        }
        output << "]}";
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

    // Stable, dependency-free JSON snapshot suitable for benchmark artifacts.
    // std::map ordering makes output deterministic across runs.
    [[nodiscard]] std::string to_json() const {
        const auto escape = [](std::string_view input) {
            std::string output;
            constexpr char hex[] = "0123456789abcdef";
            for (const char raw : input) {
                const auto ch = static_cast<unsigned char>(raw);
                switch (ch) {
                case '"': output += "\\\""; break;
                case '\\': output += "\\\\"; break;
                case '\b': output += "\\b"; break;
                case '\f': output += "\\f"; break;
                case '\n': output += "\\n"; break;
                case '\r': output += "\\r"; break;
                case '\t': output += "\\t"; break;
                default:
                    if (ch < 0x20U) {
                        output += "\\u00";
                        output += hex[(ch >> 4U) & 0x0FU];
                        output += hex[ch & 0x0FU];
                    } else output += static_cast<char>(ch);
                }
            }
            return output;
        };
        std::ostringstream output;
        output << '{';
        bool first = true;
        for (const auto& [name, value] : counters_) {
            if (!first) output << ',';
            first = false;
            output << '"' << escape(name) << "\":" << value;
        }
        output << '}';
        return output.str();
    }

    void reset() noexcept { counters_.clear(); }

private:
    std::map<std::string, u64> counters_;
};

} // namespace rvlabs::simulation
