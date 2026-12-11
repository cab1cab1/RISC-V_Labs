add_executable(rvlabs_smoke smoke.cpp)
target_link_libraries(rvlabs_smoke PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_smoke COMMAND rvlabs_smoke)

add_test(NAME rvlabs_cli_help COMMAND rvlabs --help)
add_test(NAME rvlabs_cli_cpu_demo COMMAND rvlabs cpu-demo)
add_test(NAME rvlabs_cli_gpu_demo COMMAND rvlabs gpu-demo)

add_executable(rvlabs_ooo_test ooo.cpp)
target_link_libraries(rvlabs_ooo_test PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_ooo COMMAND rvlabs_ooo_test)
