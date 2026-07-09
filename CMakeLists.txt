cmake_minimum_required(VERSION 3.16)
project(penguinvl_ncnn_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NCNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn-20260526-ubuntu-2404" CACHE PATH "ncnn release root")

if(NOT EXISTS "${NCNN_ROOT}/include/ncnn/net.h")
    message(FATAL_ERROR "NCNN_ROOT is invalid: ${NCNN_ROOT}; expected include/ncnn/net.h")
endif()

if(NOT EXISTS "${NCNN_ROOT}/lib")
    message(FATAL_ERROR "NCNN_ROOT is invalid: ${NCNN_ROOT}; expected lib directory")
endif()

find_package(OpenMP REQUIRED)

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

function(add_penguinvl_ncnn_tool target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE "${NCNN_ROOT}/include/ncnn")
    target_link_directories(${target} PRIVATE "${NCNN_ROOT}/lib")
    target_link_libraries(${target} PRIVATE ${PENGUINVL_NCNN_COMMON_LIBS})
endfunction()

add_penguinvl_ncnn_tool(penguinvl_vision_runtime tools/penguinvl_vision_runtime.cpp)
add_penguinvl_ncnn_tool(penguinvl_end_to_end_runtime tools/penguinvl_end_to_end_runtime.cpp)
add_penguinvl_ncnn_tool(penguinvl_llm_layer_probe tools/penguinvl_llm_layer_probe.cpp)
add_penguinvl_ncnn_tool(ncnn_one_input_probe tools/ncnn_one_input_probe.cpp)
