add_executable(rvlabs_smoke smoke.cpp)
target_link_libraries(rvlabs_smoke PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_smoke COMMAND rvlabs_smoke)

add_test(NAME rvlabs_cli_help COMMAND rvlabs --help)
add_test(NAME rvlabs_cli_cpu_demo COMMAND rvlabs cpu-demo)
add_test(NAME rvlabs_cli_gpu_demo COMMAND rvlabs gpu-demo)

add_executable(rvlabs_ooo_test ooo.cpp)
target_link_libraries(rvlabs_ooo_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_ooo COMMAND rvlabs_ooo_test)

add_executable(rvlabs_ooo_traps_test ooo_traps.cpp)
target_link_libraries(rvlabs_ooo_traps_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_ooo_traps COMMAND rvlabs_ooo_traps_test)

add_executable(rvlabs_coherence_test coherence.cpp)
target_link_libraries(rvlabs_coherence_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_coherence COMMAND rvlabs_coherence_test)

add_executable(rvlabs_fpu_test fpu.cpp)
target_link_libraries(rvlabs_fpu_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_fpu COMMAND rvlabs_fpu_test)

add_executable(rvlabs_trace_test trace.cpp)
target_link_libraries(rvlabs_trace_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_trace COMMAND rvlabs_trace_test)

add_executable(rvlabs_fpu_pipeline_test fpu_pipeline.cpp)
target_link_libraries(rvlabs_fpu_pipeline_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_fpu_pipeline COMMAND rvlabs_fpu_pipeline_test)

add_executable(rvlabs_interrupt_pipeline_test interrupt_pipeline.cpp)
target_link_libraries(rvlabs_interrupt_pipeline_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_interrupt_pipeline COMMAND rvlabs_interrupt_pipeline_test)

add_executable(rvlabs_rv64c_test rv64c.cpp)
target_link_libraries(rvlabs_rv64c_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_rv64c COMMAND rvlabs_rv64c_test)

add_executable(rvlabs_rv64c_pipeline_test rv64c_pipeline.cpp)
target_link_libraries(rvlabs_rv64c_pipeline_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_rv64c_pipeline COMMAND rvlabs_rv64c_pipeline_test)

add_executable(rvlabs_cache_hierarchy_test cache_hierarchy.cpp)
target_link_libraries(rvlabs_cache_hierarchy_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_cache_hierarchy COMMAND rvlabs_cache_hierarchy_test)

add_executable(rvlabs_multicore_test multicore.cpp)
target_link_libraries(rvlabs_multicore_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_multicore COMMAND rvlabs_multicore_test)

add_executable(rvlabs_gpu_timing_test gpu_timing.cpp)
target_link_libraries(rvlabs_gpu_timing_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_gpu_timing COMMAND rvlabs_gpu_timing_test)

add_executable(rvlabs_scheduler_test scheduler.cpp)
target_link_libraries(rvlabs_scheduler_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_scheduler COMMAND rvlabs_scheduler_test)

add_executable(rvlabs_rvv_test rvv.cpp)
target_link_libraries(rvlabs_rvv_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_rvv COMMAND rvlabs_rvv_test)

add_executable(rvlabs_rvv_pipeline_test rvv_pipeline.cpp)
target_link_libraries(rvlabs_rvv_pipeline_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_rvv_pipeline COMMAND rvlabs_rvv_pipeline_test)

add_executable(rvlabs_rvv_ooo_test rvv_ooo.cpp)
target_link_libraries(rvlabs_rvv_ooo_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_rvv_ooo COMMAND rvlabs_rvv_ooo_test)
