add_executable(rvlabs_bench benchmark.cpp)
target_link_libraries(rvlabs_bench PRIVATE RISCVLabs::Core)
