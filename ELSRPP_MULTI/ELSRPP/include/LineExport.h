#pragma once

#include "LineSweep.h"
#include <cstddef>
#include <string>
#include <vector>

struct LineExportStats
{
    std::size_t lines = 0;
    std::size_t observations = 0;
    std::size_t excludedObservations = 0;
    std::size_t invalidGeometry = 0;
    std::size_t insufficientSupport = 0;
};

// Output line IDs start at 1 and follow OBJ l-record / text-row order.
// Track, camera and image-line IDs retain their zero-based internal indexing.
LineExportStats exportLineResults(const std::string& outputFolder,
                                 const cv::Mat& lines3D,
                                 const SPACE_REC& tracks,
                                 const std::vector<cv::Mat>& imageLines,
                                 const std::vector<std::string>& imageNames,
                                 const cv::Vec3d& worldOrigin = cv::Vec3d(0.0, 0.0, 0.0));
