cmake_minimum_required(VERSION 3.16)
project(penguinvl_ncnn_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NCNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn-20260526-ubuntu-2404" CACHE PATH "ncnn release root")

find_package(OpenMP REQUIRED)

add_executable(penguinvl_vision_runtime tools/penguinvl_vision_runtime.cpp)
target_include_directories(penguinvl_vision_runtime PRIVATE "${NCNN_ROOT}/include/ncnn")
target_link_directories(penguinvl_vision_runtime PRIVATE "${NCNN_ROOT}/lib")
target_link_libraries(
    penguinvl_vision_runtime
    PRIVATE
        ncnn
        glslang
        SPIRV
        MachineIndependent
        OSDependent
        GenericCodeGen
        glslang-default-resource-limits
        OpenMP::OpenMP_CXX
        pthread
        dl
)

add_executable(penguinvl_end_to_end_runtime tools/penguinvl_end_to_end_runtime.cpp)
target_include_directories(penguinvl_end_to_end_runtime PRIVATE "${NCNN_ROOT}/include/ncnn")
target_link_directories(penguinvl_end_to_end_runtime PRIVATE "${NCNN_ROOT}/lib")
target_link_libraries(
    penguinvl_end_to_end_runtime
    PRIVATE
        ncnn
        glslang
        SPIRV
        MachineIndependent
        OSDependent
        GenericCodeGen
        glslang-default-resource-limits
        OpenMP::OpenMP_CXX
        pthread
        dl
)

add_executable(penguinvl_llm_layer_probe tools/penguinvl_llm_layer_probe.cpp)
target_include_directories(penguinvl_llm_layer_probe PRIVATE "${NCNN_ROOT}/include/ncnn")
target_link_directories(penguinvl_llm_layer_probe PRIVATE "${NCNN_ROOT}/lib")
target_link_libraries(
    penguinvl_llm_layer_probe
    PRIVATE
        ncnn
        glslang
        SPIRV
        MachineIndependent
        OSDependent
        GenericCodeGen
        glslang-default-resource-limits
        OpenMP::OpenMP_CXX
        pthread
        dl
)

add_executable(ncnn_one_input_probe tools/ncnn_one_input_probe.cpp)
target_include_directories(ncnn_one_input_probe PRIVATE "${NCNN_ROOT}/include/ncnn")
target_link_directories(ncnn_one_input_probe PRIVATE "${NCNN_ROOT}/lib")
target_link_libraries(
    ncnn_one_input_probe
    PRIVATE
        ncnn
        glslang
        SPIRV
        MachineIndependent
        OSDependent
        GenericCodeGen
        glslang-default-resource-limits
        OpenMP::OpenMP_CXX
        pthread
        dl
)
