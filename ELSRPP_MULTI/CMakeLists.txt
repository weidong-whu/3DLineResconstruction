cmake_minimum_required(VERSION 3.15)
project(3DLineReconstruction LANGUAGES CXX)

if(MSVC)
    add_compile_options(/utf-8)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_LEGACY_TARGETS "Build visualSFM (VSFM) and pixel4D (pixel4d) targets" ON)
option(BUILD_TOOLS "Build cross-block line fusion tool (fuse_blocks)" ON)
option(BUILD_TESTING "Build C++ unit check executables" ON)

add_subdirectory(ELSRPP)
add_subdirectory(photoscan)

if(BUILD_TOOLS)
    add_subdirectory(tools/fuse_blocks)
endif()

if(BUILD_LEGACY_TARGETS)
    add_subdirectory(visualSFM)
    add_subdirectory(pixel4D)
endif()
