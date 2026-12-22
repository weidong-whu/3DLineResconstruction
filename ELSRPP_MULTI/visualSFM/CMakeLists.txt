project(VisualSFM LANGUAGES CXX)

add_executable(VSFM main_visualSFM.cpp)
target_link_libraries(VSFM PRIVATE ELSRPP)
target_include_directories(VSFM PRIVATE ${CMAKE_SOURCE_DIR}/ELSRPP)

if(WIN32 AND ELSRPP_OPENCV_WORLD_DLL AND EXISTS "${ELSRPP_OPENCV_WORLD_DLL}")
    add_custom_command(TARGET VSFM POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ELSRPP_OPENCV_WORLD_DLL}"
            "$<TARGET_FILE_DIR:VSFM>/"
        COMMENT "Copying OpenCV world DLL next to VSFM"
    )
endif()
