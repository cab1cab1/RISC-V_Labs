add_executable(rvlabs_smoke smoke.cpp)
target_link_libraries(rvlabs_smoke PRIVATE RISCVLabs::Core)
add_test(NAME rvlabs_smoke COMMAND rvlabs_smoke)
