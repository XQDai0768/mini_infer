cmake_minimum_required(VERSION 3.16)

project(MiniInfer
    VERSION 1.0.0
    DESCRIPTION "CPU tensor runtime for MiniInfer"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(mini_infer_core STATIC
    src/core/tensor.cc
    src/core/storage.cc
    src/core/cpu_allocator.cc
)

target_compile_features(mini_infer_core PUBLIC cxx_std_17)
target_include_directories(mini_infer_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include/core
)

include(CTest)
if(BUILD_TESTING)
    add_executable(mini_infer tests/test_tensor.cc)
    target_link_libraries(mini_infer PRIVATE mini_infer_core)

    # The test suite uses assert, including in Release builds.
    if(MSVC)
        target_compile_options(mini_infer PRIVATE /UNDEBUG)
    else()
        target_compile_options(mini_infer PRIVATE -UNDEBUG)
    endif()
    add_test(NAME tensor COMMAND mini_infer)
endif()
