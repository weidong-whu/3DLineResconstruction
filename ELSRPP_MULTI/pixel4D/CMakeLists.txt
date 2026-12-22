project(pixel4d LANGUAGES CXX)

add_executable(pixel4d main_pixel4D.cpp)
target_link_libraries(pixel4d PRIVATE ELSRPP)
target_include_directories(pixel4d PRIVATE ${CMAKE_SOURCE_DIR}/ELSRPP)

if(WIN32 AND ELSRPP_OPENCV_WORLD_DLL AND EXISTS "${ELSRPP_OPENCV_WORLD_DLL}")
    add_custom_command(TARGET pixel4d POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ELSRPP_OPENCV_WORLD_DLL}"
            "$<TARGET_FILE_DIR:pixel4d>/"
        COMMENT "Copying OpenCV world DLL next to pixel4d"
    )
endif()
