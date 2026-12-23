#include "rvlabs/simulation/trace.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAILED: " #expr << '\n'; ++failures; } } while (false)

int main() {
    using namespace rvlabs;
    int failures = 0;

    simulation::TraceRecorder trace;
    trace.record({1, "cpu", "retire", 0, 0, 0x1000, 0, 42});
    trace.record({2, "gpu", "bank\"conflict", 1, 3, 0x20, 0x180, 31});
    trace.record({3, "memory", "load-latency", 0, 0, 0x40, 0x200, 0xCAFE, 5});
    const std::string json = trace.to_json_lines();
    CHECK(trace.size() == 3);
    CHECK(json.find("bank\\\"conflict") != std::string::npos);
    CHECK(json.find("\"core\":1") != std::string::npos);
    CHECK(json.find("\"value\":31") != std::string::npos);
    const std::string chrome = trace.to_chrome_trace_json();
    CHECK(chrome.find("\"traceEvents\":[") != std::string::npos);
    CHECK(chrome.find("\"ph\":\"i\"") != std::string::npos);
    CHECK(chrome.find("\"cat\":\"gpu\"") != std::string::npos);
    CHECK(chrome.find("\"ts\":2") != std::string::npos);
    CHECK(chrome.find("bank\\\"conflict") != std::string::npos);
    CHECK(chrome.find("\"ph\":\"X\"") != std::string::npos);
    CHECK(chrome.find("\"dur\":5") != std::string::npos);
    CHECK(json.find("\"duration\":5") != std::string::npos);
    trace.clear();
    CHECK(trace.empty());
    CHECK(trace.to_chrome_trace_json() == "{\"traceEvents\":[]}");

    simulation::Profiler profiler;
    profiler.add("instructions", 4);
    profiler.add("instructions", 3);
    profiler.set("cycles", 9);
    CHECK(profiler.get("instructions") == 7);
    CHECK(profiler.get("cycles") == 9);
    CHECK(profiler.get("missing") == 0);
    CHECK(profiler.snapshot().size() == 2);
    CHECK(profiler.to_json() == "{\"cycles\":9,\"instructions\":7}");
    profiler.set("quoted\"metric", 11);
    profiler.set("control\nmetric", 12);
    const std::string profiler_json = profiler.to_json();
    CHECK(profiler_json.find("\"quoted\\\"metric\":11") != std::string::npos);
    CHECK(profiler_json.find("\"control\\nmetric\":12") != std::string::npos);
    profiler.set("saturating", std::numeric_limits<u64>::max());
    profiler.add("saturating", 1);
    CHECK(profiler.get("saturating") == std::numeric_limits<u64>::max());
    profiler.reset();
    CHECK(profiler.snapshot().empty());

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
