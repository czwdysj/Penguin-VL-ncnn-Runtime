cmake_minimum_required(VERSION 3.16)
project(penguinvl_ncnn_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NCNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn-20260526-ubuntu-2404" CACHE PATH "ncnn release root")
set(PENGUINVL_NCNN_ROOT "${NCNN_ROOT}")

if(NOT EXISTS "${PENGUINVL_NCNN_ROOT}/include/ncnn/net.h" AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND EXISTS "${NCNN_ROOT}/x64/include/ncnn/net.h")
    set(PENGUINVL_NCNN_ROOT "${NCNN_ROOT}/x64")
elseif(NOT EXISTS "${PENGUINVL_NCNN_ROOT}/include/ncnn/net.h" AND CMAKE_SIZEOF_VOID_P EQUAL 4 AND EXISTS "${NCNN_ROOT}/x86/include/ncnn/net.h")
    set(PENGUINVL_NCNN_ROOT "${NCNN_ROOT}/x86")
elseif(NOT EXISTS "${PENGUINVL_NCNN_ROOT}/include/ncnn/net.h" AND CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64" AND EXISTS "${NCNN_ROOT}/arm64/include/ncnn/net.h")
    set(PENGUINVL_NCNN_ROOT "${NCNN_ROOT}/arm64")
endif()

if(NOT EXISTS "${PENGUINVL_NCNN_ROOT}/include/ncnn/net.h")
    message(FATAL_ERROR "NCNN_ROOT is invalid: ${NCNN_ROOT}; expected include/ncnn/net.h or an architecture subdirectory containing it")
endif()

if(NOT EXISTS "${PENGUINVL_NCNN_ROOT}/lib")
    message(FATAL_ERROR "NCNN_ROOT is invalid: ${NCNN_ROOT}; expected lib directory")
endif()

message(STATUS "Using ncnn root: ${PENGUINVL_NCNN_ROOT}")

find_package(OpenMP REQUIRED)
find_package(ZLIB REQUIRED)

set(PENGUINVL_NCNN_COMMON_LIBS
    ncnn
    glslang
    SPIRV
    MachineIndependent
    OSDependent
    GenericCodeGen
    glslang-default-resource-limits
    OpenMP::OpenMP_CXX
)

if(UNIX AND NOT APPLE)
    list(APPEND PENGUINVL_NCNN_COMMON_LIBS pthread dl)
endif()

function(add_penguinvl_ncnn_tool target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE "${PENGUINVL_NCNN_ROOT}/include/ncnn")
    target_link_directories(${target} PRIVATE "${PENGUINVL_NCNN_ROOT}/lib")
    target_link_libraries(${target} PRIVATE ${PENGUINVL_NCNN_COMMON_LIBS})
    if(WIN32)
        target_compile_definitions(${target} PRIVATE NOMINMAX)
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8)
    endif()
endfunction()

add_penguinvl_ncnn_tool(penguinvl
    src/penguinvl.cpp
    src/cli.cpp
    src/image_processor.cpp
    src/prompt.cpp
    src/inference/penguinvl_pipeline.cpp
)
target_link_libraries(penguinvl PRIVATE ZLIB::ZLIB)
add_penguinvl_ncnn_tool(penguinvl_npy_runtime src/inference/penguinvl_npy_runtime.cpp)
add_penguinvl_ncnn_tool(penguinvl_vision_runtime src/inference/penguinvl_vision_runtime.cpp)

add_penguinvl_ncnn_tool(penguinvl_llm_layer_probe tools/cpp/penguinvl_llm_layer_probe.cpp)
add_penguinvl_ncnn_tool(ncnn_one_input_probe tools/cpp/ncnn_one_input_probe.cpp)
