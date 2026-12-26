cmake_minimum_required(VERSION 3.18)
project(pit_alpha_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)
find_package(pybind11 REQUIRED)

pybind11_add_module(pit_alpha_core src/pit_alpha_core.cpp)
target_compile_options(pit_alpha_core PRIVATE -O3)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pit_alpha_core PRIVATE OpenMP::OpenMP_CXX)
endif()
