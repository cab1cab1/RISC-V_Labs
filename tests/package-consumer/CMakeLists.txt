cmake_minimum_required(VERSION 3.25)

project(RISCVLabsPackageConsumer LANGUAGES CXX)

find_package(RISCVLabs CONFIG REQUIRED)

add_executable(rvlabs_package_consumer main.cpp)
target_link_libraries(rvlabs_package_consumer PRIVATE RISCVLabs::Core)

enable_testing()
add_test(NAME rvlabs_installed_package_consumer COMMAND rvlabs_package_consumer)
