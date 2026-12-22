cmake_minimum_required(VERSION 3.15)
project(FuseBlocks LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)

add_executable(fuse_blocks fuse_blocks.cpp)

if(OpenMP_CXX_FOUND)
    target_link_libraries(fuse_blocks PRIVATE OpenMP::OpenMP_CXX)
endif()
