cmake_minimum_required(VERSION 3.25)

project(RISCV_Labs VERSION 1.0.0
    DESCRIPTION "CPU and GPU architecture simulator"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RVLABS_BUILD_TESTS "Build smoke and unit tests" ON)
option(RVLABS_BUILD_BENCHMARKS "Build benchmark targets" OFF)
option(RVLABS_ENABLE_LTO "Enable link-time optimization" OFF)
option(RVLABS_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)

if(MSVC)
    add_compile_options(/W4 /permissive- /Zc:__cplusplus)
    if(RVLABS_WARNINGS_AS_ERRORS)
        add_compile_options(/WX)
    endif()
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Wconversion
        -Wsign-conversion -Wshadow -Wnon-virtual-dtor
        -Wold-style-cast -Woverloaded-virtual)
    if(RVLABS_WARNINGS_AS_ERRORS)
        add_compile_options(-Werror)
    endif()
endif()

if(RVLABS_ENABLE_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT RVLABS_IPO_SUPPORTED OUTPUT RVLABS_IPO_ERROR)
    if(RVLABS_IPO_SUPPORTED)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    else()
        message(WARNING "LTO unavailable: ${RVLABS_IPO_ERROR}")
    endif()
endif()

add_library(rvlabs_core STATIC
    src/cpu/cpu.cpp
    src/cpu/multicore.cpp
    src/cpu/branch_predictor.cpp
    src/cpu/csr.cpp
    src/cpu/pipeline.cpp
    src/cpu/ooo.cpp
    src/cpu/fpu.cpp
    src/gpu/gpu.cpp
    src/memory/memory.cpp
    src/memory/cache.cpp
    src/memory/coherence.cpp
    src/simulation/scheduler.cpp
    src/header_check.cpp)
add_library(RISCVLabs::Core ALIAS rvlabs_core)
set_target_properties(rvlabs_core PROPERTIES EXPORT_NAME Core)

target_include_directories(rvlabs_core PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(rvlabs_core PUBLIC cxx_std_23)

add_executable(rvlabs src/main.cpp)
target_link_libraries(rvlabs PRIVATE RISCVLabs::Core)

if(RVLABS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(RVLABS_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/RISCVLabsConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/RISCVLabsConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/RISCVLabs")
write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/RISCVLabsConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)

install(TARGETS rvlabs RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS rvlabs_core
    EXPORT RISCVLabsTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT RISCVLabsTargets
    FILE RISCVLabsTargets.cmake
    NAMESPACE RISCVLabs::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/RISCVLabs)
install(FILES
    "${PROJECT_BINARY_DIR}/RISCVLabsConfig.cmake"
    "${PROJECT_BINARY_DIR}/RISCVLabsConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/RISCVLabs)
install(FILES README.md LICENSE DESTINATION .)

set(CPACK_PACKAGE_NAME "rvlabs")
set(CPACK_PACKAGE_VENDOR "RISC-V Labs")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "RISC-V CPU and GPU architecture simulator")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_INSTALL_DIRECTORY "RISC-V Labs")
if(WIN32)
    set(CPACK_GENERATOR "ZIP")
else()
    set(CPACK_GENERATOR "TGZ")
endif()
include(CPack)

message(STATUS "RISC-V Labs ${PROJECT_VERSION} | C++23")
message(STATUS "Tests: ${RVLABS_BUILD_TESTS} | Benchmarks: ${RVLABS_BUILD_BENCHMARKS} | LTO: ${RVLABS_ENABLE_LTO}")
