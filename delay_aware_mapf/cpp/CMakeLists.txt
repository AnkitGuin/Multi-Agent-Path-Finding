cmake_minimum_required(VERSION 3.18)
project(vec_mapf_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)
find_package(OpenMP)

nanobind_add_module(vec_mapf_sim vec_mapf_sim.cpp)

if(MSVC)
    target_compile_options(vec_mapf_sim PRIVATE /O2 /openmp)
else()
    target_compile_options(vec_mapf_sim PRIVATE -O3 -march=native)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(vec_mapf_sim PRIVATE OpenMP::OpenMP_CXX)
endif()
