cmake_minimum_required(VERSION 3.25)

project(RISCV_Labs
    VERSION 0.1.0
    DESCRIPTION "Cycle-accurate CPU and GPU architecture simulator"
    LANGUAGES CXX
)

# ============================================================
# Project configuration
# ============================================================

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================
# Build options
# ============================================================

option(RVLABS_BUILD_TESTS
    "Build unit and integration tests"
    ON
)

option(RVLABS_BUILD_BENCHMARKS
    "Build performance benchmarks"
    ON
)

option(RVLABS_ENABLE_LTO
    "Enable link-time optimization"
    OFF
)

option(RVLABS_WARNINGS_AS_ERRORS
    "Treat compiler warnings as errors"
    OFF
)

# ============================================================
# Compiler configuration
# ============================================================

if(MSVC)
    add_compile_options(
        /W4
        /permissive-
        /Zc:__cplusplus
    )
else()
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wsign-conversion
        -Wshadow
        -Wnon-virtual-dtor
        -Wold-style-cast
        -Woverloaded-virtual
    )
endif()

if(RVLABS_WARNINGS_AS_ERRORS)
    if(MSVC)
        add_compile_options(/WX)
    else()
        add_compile_options(-Werror)
    endif()
endif()

# ============================================================
# Link-time optimization
# ============================================================

if(RVLABS_ENABLE_LTO)
    include(CheckIPOSupported)

    check_ipo_supported(
        RESULT RVLABS_IPO_SUPPORTED
        OUTPUT RVLABS_IPO_ERROR
    )

    if(RVLABS_IPO_SUPPORTED)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    else()
        message(WARNING
            "LTO is unavailable: ${RVLABS_IPO_ERROR}"
        )
    endif()
endif()

# ============================================================
# Dependencies
# ============================================================

# Initially dependency-free.
# Future candidates:
# - GoogleTest
# - Google Benchmark
# - Vulkan
# - fmt

# ============================================================
# Core library
# ============================================================

add_library(rvlabs_core STATIC
    src/cpu/cpu.cpp
    src/memory/memory.cpp
    src/simulation/scheduler.cpp
)

target_include_directories(rvlabs_core
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

target_compile_features(rvlabs_core
    PUBLIC
        cxx_std_23
)

# ============================================================
# Main executable
# ============================================================

add_executable(rvlabs
    src/main.cpp
)

target_link_libraries(rvlabs
    PRIVATE
        rvlabs_core
)

# ============================================================
# Testing
# ============================================================

if(RVLABS_BUILD_TESTS)
    enable_testing()

    add_subdirectory(tests)
endif()

# ============================================================
# Benchmarks
# ============================================================

if(RVLABS_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# ============================================================
# Build information
# ============================================================

message(STATUS "====================================")
message(STATUS " RISC-V Labs ${PROJECT_VERSION}")
message(STATUS "====================================")
message(STATUS "C++ standard: C++23")
message(STATUS "Build tests: ${RVLABS_BUILD_TESTS}")
message(STATUS "Build benchmarks: ${RVLABS_BUILD_BENCHMARKS}")
message(STATUS "LTO: ${RVLABS_ENABLE_LTO}")
message(STATUS "====================================")
