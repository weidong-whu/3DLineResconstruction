project(PhotoScan LANGUAGES CXX)

add_executable(PhotoScanNVM main_photoscan.cpp)
target_link_libraries(PhotoScanNVM PRIVATE ELSRPP)
target_include_directories(PhotoScanNVM PRIVATE ${CMAKE_SOURCE_DIR}/ELSRPP)

if(WIN32 AND ELSRPP_OPENCV_WORLD_DLL AND EXISTS "${ELSRPP_OPENCV_WORLD_DLL}")
    add_custom_command(TARGET PhotoScanNVM POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ELSRPP_OPENCV_WORLD_DLL}"
            "$<TARGET_FILE_DIR:PhotoScanNVM>/"
        COMMENT "Copying OpenCV world DLL next to PhotoScanNVM"
    )
endif()

if(BUILD_TESTING)
    add_executable(BoundedRasterCheck EXCLUDE_FROM_ALL tests/bounded_raster_test.cpp)
    target_link_libraries(BoundedRasterCheck PRIVATE ELSRPP)

    add_executable(PairMemoryCheck EXCLUDE_FROM_ALL tests/pair_memory_check.cpp)
    target_link_libraries(PairMemoryCheck PRIVATE ELSRPP)

    add_executable(LineExportCheck EXCLUDE_FROM_ALL tests/line_export_test.cpp)
    target_link_libraries(LineExportCheck PRIVATE ELSRPP)

    add_executable(PairTopKCheck EXCLUDE_FROM_ALL tests/pair_top_k_test.cpp)
    target_link_libraries(PairTopKCheck PRIVATE ELSRPP)

    add_executable(SafetyCheck EXCLUDE_FROM_ALL tests/safety_check.cpp)
    target_link_libraries(SafetyCheck PRIVATE ELSRPP)

    add_executable(CalibrationCheck EXCLUDE_FROM_ALL tests/calibration_check.cpp)
    target_link_libraries(CalibrationCheck PRIVATE ELSRPP)

    add_executable(GeomFilterCheck EXCLUDE_FROM_ALL tests/geom_filter_check.cpp)
    target_link_libraries(GeomFilterCheck PRIVATE ELSRPP)
endif()
