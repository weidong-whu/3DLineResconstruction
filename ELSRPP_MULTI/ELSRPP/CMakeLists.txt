cmake_minimum_required(VERSION 3.15)
project(ELSRPP_LIB LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(NLopt REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem)
find_package(OpenMP REQUIRED)

find_path(TCLAP_INCLUDE_DIR tclap/CmdLine.h)
if(NOT TCLAP_INCLUDE_DIR)
    message(FATAL_ERROR "TCLAP headers (tclap/CmdLine.h) not found. Install tclap or pass -DTCLAP_INCLUDE_DIR=...")
endif()

file(GLOB_RECURSE ELSRPP_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
file(GLOB_RECURSE ELSRPP_headers CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/*.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp
)

add_library(ELSRPP ${ELSRPP_sources} ${ELSRPP_headers})

target_include_directories(ELSRPP PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${Boost_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${TCLAP_INCLUDE_DIR}
    ${EIGEN3_INCLUDE_DIRS}
    ${NLOPT_INCLUDE_DIRS}
)

target_link_libraries(ELSRPP PUBLIC
    Boost::filesystem
    ${OpenCV_LIBRARIES}
)

if(TARGET NLopt::nlopt_cxx)
    target_link_libraries(ELSRPP PUBLIC NLopt::nlopt_cxx)
else()
    target_link_libraries(ELSRPP PUBLIC NLopt::nlopt)
endif()

if(TARGET Eigen3::Eigen)
    target_link_libraries(ELSRPP PUBLIC Eigen3::Eigen)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(ELSRPP PUBLIC OpenMP::OpenMP_CXX)
endif()

if(WIN32 AND DEFINED OpenCV_DIR)
    set(_el_cv_dll "${OpenCV_DIR}/../bin/opencv_world${OpenCV_VERSION_MAJOR}${OpenCV_VERSION_MINOR}${OpenCV_VERSION_PATCH}.dll")
    if(EXISTS "${_el_cv_dll}")
        set(ELSRPP_OPENCV_WORLD_DLL "${_el_cv_dll}" CACHE INTERNAL "Detected OpenCV world DLL path")
    else()
        set(ELSRPP_OPENCV_WORLD_DLL "" CACHE INTERNAL "Detected OpenCV world DLL path")
    endif()
endif()

# Organize source groups in Visual Studio by directory structure.
foreach(_source IN LISTS ELSRPP_sources)
    file(RELATIVE_PATH _source_rel "${CMAKE_CURRENT_SOURCE_DIR}/src" "${_source}")
    get_filename_component(_source_path "${_source_rel}" PATH)
    source_group("Source Files\\${_source_path}" FILES "${_source}")
endforeach()

foreach(_header IN LISTS ELSRPP_headers)
    file(RELATIVE_PATH _header_rel "${CMAKE_CURRENT_SOURCE_DIR}/include" "${_header}")
    get_filename_component(_header_path "${_header_rel}" PATH)
    source_group("Header Files\\${_header_path}" FILES "${_header}")
endforeach()
