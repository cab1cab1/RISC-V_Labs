#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/simulation/integration.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::cerr << "CHECK failed at " << __FILE__ << ':' << __LINE__ \
                  << ": " #condition "\n"; \
        ++failures; \
    } \
} while (false)

int main() {
    using namespace rvlabs;
    int failures = 0;
    memory::Memory shared(1024);
    shared.write32(64, 0xCAFEBABEU);

    gpu::GPU device(1);
    simulation::TraceRecorder gpu_trace;
    device.set_trace_recorder(&gpu_trace);
    device.set_memory_access_latency(3);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        device.warp(0).lane(lane).write_address_register(1, 64);

    const std::vector<gpu::Instruction> program{
        {gpu::Opcode::Load32, 2, 1, 0, 0},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    device.run(program, shared, 8);

    CHECK(device.warp(0).lane(0).read_register(2) == 0xCAFEBABEU);
    CHECK(device.warp(0).lane(31).read_register(2) == 0xCAFEBABEU);
    CHECK(device.statistics().memory_operations == gpu::Warp::SIZE);
    CHECK(device.statistics().memory_transactions == 1);
    CHECK(device.statistics().memory_latency_stall_cycles == 3);
    CHECK(device.statistics().memory_stall_cycles == 3);
    CHECK(device.cycles() == 5);
    const std::string gpu_chrome_trace = gpu_trace.to_chrome_trace_json();
    CHECK(gpu_chrome_trace.find("\\\"ph\\\":\\\"X\\\"") != std::string::npos);
    CHECK(gpu_chrome_trace.find("\\\"dur\\\":3") != std::string::npos);

    // Zero latency preserves the previous functional timing behavior.
    gpu::GPU no_latency(1);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        no_latency.warp(0).lane(lane).write_address_register(1, 64);
    no_latency.run(program, shared, 4);
    CHECK(no_latency.statistics().memory_latency_stall_cycles == 0);
    CHECK(no_latency.cycles() == 2);

    // The optional global cache participates in real lane reads and writes.
    memory::Memory cached_memory(1024);
    cached_memory.write32(128, 0x12345678U);
    gpu::GPU cached_gpu(1);
    memory::CacheConfig cache_config{};
    cache_config.capacity_bytes = 256;
    cache_config.line_size = 64;
    cache_config.associativity = 1;
    cache_config.hit_latency = 1;
    cache_config.miss_latency = 5;
    cached_gpu.enable_global_cache(cache_config);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        cached_gpu.warp(0).lane(lane).write_address_register(1, 128);
    cached_gpu.run(program, cached_memory, 16);
    CHECK(cached_gpu.warp(0).lane(17).read_register(2) == 0x12345678U);
    CHECK(cached_gpu.statistics().global_cache_misses == 1);
    CHECK(cached_gpu.statistics().global_cache_hits == 31);
    CHECK(cached_gpu.statistics().memory_latency_stall_cycles == 5);
    CHECK(cached_gpu.statistics().memory_requests_issued == 1);
    CHECK(cached_gpu.statistics().memory_requests_completed == 1);

    // Register-file and shared-memory allocation limit resident warps.
    gpu::GPU occupancy_gpu(4);
    occupancy_gpu.set_compute_unit_count(1);
    occupancy_gpu.set_max_resident_warps_per_compute_unit(4);
    occupancy_gpu.set_register_file_registers_per_compute_unit(4096);
    occupancy_gpu.set_shared_memory_capacity_per_compute_unit(2048);
    occupancy_gpu.set_shared_memory_per_warp(1024);
    occupancy_gpu.set_warp_issue_width(2);
    const std::vector<gpu::Instruction> halt_program{{gpu::Opcode::Halt, 0, 0, 0, 0}};
    occupancy_gpu.run(halt_program, 8);
    CHECK(occupancy_gpu.statistics().warp_launches == 4);
    CHECK(occupancy_gpu.statistics().max_resident_warps == 2);
    CHECK(occupancy_gpu.statistics().resident_warp_cycles == 4);
    CHECK(occupancy_gpu.statistics().compute_unit_active_cycles == 2);
    CHECK(occupancy_gpu.cycles() == 2);

    // A finite global request queue applies backpressure while another warp's
    // memory request remains outstanding.
    memory::Memory queued_memory(1024);
    queued_memory.write32(0, 0xA5A5A5A5U);
    gpu::GPU queued_gpu(2);
    queued_gpu.set_warp_issue_width(2);
    queued_gpu.set_memory_request_queue_capacity(1);
    queued_gpu.set_memory_request_issue_width(1);
    queued_gpu.set_memory_access_latency(3);
    for (std::size_t warp = 0; warp < queued_gpu.warp_count(); ++warp)
        for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
            queued_gpu.warp(warp).lane(lane).write_address_register(1, 0);
    const std::vector<gpu::Instruction> queued_program{
        {gpu::Opcode::Load32, 2, 1, 0, 0},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    queued_gpu.run(queued_program, queued_memory, 32);
    CHECK(queued_gpu.statistics().memory_requests_issued == 2);
    CHECK(queued_gpu.statistics().memory_requests_completed == 2);
    CHECK(queued_gpu.statistics().max_memory_queue_depth == 1);
    CHECK(queued_gpu.statistics().memory_queue_stall_cycles > 0);
    CHECK(queued_gpu.warp(1).lane(31).read_register(2) == 0xA5A5A5A5U);

    // Four 32-bit elements execute as one 128-bit SIMD register operation.
    memory::Memory vector_memory(1024);
    gpu::GPU vector_gpu(1);
    vector_gpu.set_bank_conflict_penalty(0);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane) {
        auto& thread = vector_gpu.warp(0).lane(lane);
        thread.write_address_register(1, static_cast<address_t>(lane * 16U));
        thread.write_vector_register(1, gpu::Vector128{{1U, 2U, 3U, 4U}});
        thread.write_vector_register(2, gpu::Vector128{{10U, 20U, 30U, 40U}});
    }
    const std::vector<gpu::Instruction> vector_program{
        {gpu::Opcode::VectorAdd, 3, 1, 2, 0},
        {gpu::Opcode::StoreVector128, 0, 1, 3, 0},
        {gpu::Opcode::LoadVector128, 4, 1, 0, 0},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    vector_gpu.run(vector_program, vector_memory, 16);
    CHECK(vector_gpu.warp(0).lane(0).read_vector_register(4)[0] == 11U);
    CHECK(vector_gpu.warp(0).lane(0).read_vector_register(4)[3] == 44U);
    CHECK(vector_gpu.warp(0).lane(31).read_vector_register(4)[2] == 33U);
    CHECK(vector_memory.read32(31U * 16U + 12U) == 44U);
    CHECK(vector_gpu.statistics().memory_operations == 256);
    CHECK(vector_gpu.statistics().memory_transactions == 8);

    // Compute units own isolated shared-memory scratchpads.
    gpu::GPU shared_gpu(2);
    shared_gpu.set_compute_unit_count(2);
    shared_gpu.set_max_resident_warps_per_compute_unit(1);
    shared_gpu.set_shared_memory_capacity_per_compute_unit(256);
    shared_gpu.set_shared_memory_per_warp(256);
    for (std::size_t warp = 0; warp < shared_gpu.warp_count(); ++warp) {
        for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane) {
            auto& thread = shared_gpu.warp(warp).lane(lane);
            thread.write_address_register(1, 0);
            thread.write_register(2, warp == 0 ? 111U : 222U);
        }
    }
    const std::vector<gpu::Instruction> shared_program{
        {gpu::Opcode::StoreShared32, 0, 1, 2, 0},
        {gpu::Opcode::LoadShared32, 3, 1, 0, 0},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    shared_gpu.run(shared_program, 8);
    CHECK(shared_gpu.warp(0).lane(0).read_register(3) == 111U);
    CHECK(shared_gpu.warp(1).lane(0).read_register(3) == 222U);
    CHECK(shared_gpu.statistics().shared_memory_transactions == 4);
    CHECK(shared_gpu.statistics().global_memory_transactions == 0);
    CHECK(shared_gpu.statistics().memory_requests_issued == 0);
    CHECK(shared_gpu.statistics().memory_operations == 128);

    // GPU execution can drive a shared global scheduler while a CPU
    // pipeline advances on the same cycle edges.
    memory::Memory cosim_memory(128);
    cosim_memory.write32(0, 0x00100073U); // EBREAK
    cpu::PipelineCPU cosim_pipeline(cosim_memory);
    simulation::Scheduler global_clock(1000);
    simulation::schedule_pipeline(global_clock, "cpu", cosim_pipeline);
    gpu::GPU cosim_gpu(1);
    const std::vector<gpu::Instruction> cosim_program{
        {gpu::Opcode::Add, 1, 0, 0, 0},
        {gpu::Opcode::Add, 1, 0, 0, 0},
        {gpu::Opcode::Add, 1, 0, 0, 0},
        {gpu::Opcode::Add, 1, 0, 0, 0},
        {gpu::Opcode::Add, 1, 0, 0, 0},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    cosim_gpu.run_scheduled(cosim_program, cosim_memory, global_clock, 10);
    CHECK(cosim_gpu.cycles() == 6U);
    CHECK(global_clock.clock().cycles() == cosim_gpu.cycles());
    CHECK(global_clock.component_tick_counts().at("cpu") == cosim_gpu.cycles());
    CHECK(cosim_pipeline.halted());

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
