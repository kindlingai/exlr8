cmake_minimum_required(VERSION 3.21)
project(exlr8_rocm_enc LANGUAGES CXX)

option(EXLR8_ROCM "Build AMD ROCm HIP encoder shared library (libexlr8_rocm_enc.so)" ON)
option(EXLR8_BUILD_CPU "Build portable C++17 CPU reference encoder shared library (libexlr8_cpu_enc.so)" ON)
set(EXLR8_HIP_ARCHS "gfx1201" CACHE STRING "Semicolon-separated AMDGPU target architectures (e.g. gfx1201;gfx1100;gfx942)")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(EXLR8_BUILD_CPU)
  add_library(exlr8_cpu_enc SHARED viterbi_cpu.cpp)
  target_include_directories(exlr8_cpu_enc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(exlr8_cpu_enc PRIVATE -O3 -Wall -Wextra)
endif()

if(EXLR8_ROCM)
  set(CMAKE_HIP_ARCHITECTURES "${EXLR8_HIP_ARCHS}")
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)

  list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}" "/opt/rocm")
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(hipsolver REQUIRED)

  add_library(exlr8_rocm_enc SHARED viterbi_hip.hip)
  set_source_files_properties(viterbi_hip.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(exlr8_rocm_enc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(exlr8_rocm_enc PRIVATE hip::device roc::hipblas roc::hipsolver)
  target_compile_options(exlr8_rocm_enc PRIVATE -O3 -Wall -Wextra)
endif()
