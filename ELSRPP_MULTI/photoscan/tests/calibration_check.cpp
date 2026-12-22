#include "CameraCalibration.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
void require(bool condition, const char* msg)
{
    if (!condition)
        throw std::runtime_error(msg);
}
} // namespace

int main()
{
    // 1. Round-trip distort -> undistort with UAVD4L Metashape parameters
    CameraCalibration uav;
    uav.width = 4056;
    uav.height = 3040;
    uav.f = 2892.4023242774451;
    uav.cx = -7.1470403938659901;
    uav.cy = 21.465031105681177;
    uav.k1 = 0.0056055795811862322;
    uav.k2 = 0.0059692716597622777;
    uav.k3 = -0.025192508916692873;
    uav.p1 = -0.00048760620809785391;
    uav.p2 = 0.00017946706553937684;
    require(uav.valid(), "UAV calibration should be valid");

    double maxErr = 0.0;
    for (int iy = 0; iy <= 3040; iy += 152)
    {
        for (int ix = 0; ix <= 4056; ix += 202)
        {
            const double x = (static_cast<double>(ix) - 0.5 * uav.width) / uav.f;
            const double y = (static_cast<double>(iy) - 0.5 * uav.height) / uav.f;
            double u_ms = 0.0, v_ms = 0.0;
            uav.distortNormalizedToMetashapePixel(x, y, u_ms, v_ms);
            double u_rect = 0.0, v_rect = 0.0;
            require(uav.undistortMetashapePixel(u_ms, v_ms, u_rect, v_rect), "undistort failed");
            const double err = std::hypot(u_rect - static_cast<double>(ix), v_rect - static_cast<double>(iy));
            if (err > maxErr)
                maxErr = err;
        }
    }
    require(maxErr < 1e-9, "Round-trip undistortion error exceeded 1e-9 px");
    std::cout << "Round-trip max error: " << maxErr << " px\n";

    // 2. Line segment undistortion & curved segment splitting
    CameraCalibration curved = uav;
    curved.k1 = -0.25;
    curved.k2 = 0.05;
    curved.k3 = 0.0;
    curved.p1 = 0.002;
    curved.p2 = -0.002;

    double x1_ms = 0.0, y1_ms = 0.0, x2_ms = 0.0, y2_ms = 0.0;
    curved.distortNormalizedToMetashapePixel(-0.6, 0.45, x1_ms, y1_ms);
    curved.distortNormalizedToMetashapePixel(0.6, 0.45, x2_ms, y2_ms);

    cv::Mat rawLines(1, 7, CV_32FC1);
    rawLines.at<float>(0, 0) = static_cast<float>(x1_ms - 0.5);
    rawLines.at<float>(0, 1) = static_cast<float>(y1_ms - 0.5);
    rawLines.at<float>(0, 2) = static_cast<float>(x2_ms - 0.5);
    rawLines.at<float>(0, 3) = static_cast<float>(y2_ms - 0.5);
    rawLines.at<float>(0, 4) = 0.5f * (rawLines.at<float>(0, 0) + rawLines.at<float>(0, 2));
    rawLines.at<float>(0, 5) = 0.5f * (rawLines.at<float>(0, 1) + rawLines.at<float>(0, 3));
    rawLines.at<float>(0, 6) = std::hypot(rawLines.at<float>(0, 2) - rawLines.at<float>(0, 0),
                                          rawLines.at<float>(0, 3) - rawLines.at<float>(0, 1));
    cv::Mat rectLines;
    undistortImageLines(rawLines, curved, rectLines);
    require(rectLines.rows >= 2, "Expected strongly curved line to split into >= 2 sub-segments");
    require(std::abs(rectLines.at<float>(0, 0) - (0.5 * curved.width - 0.6 * curved.f)) < 1e-2,
            "Undistorted start X mismatch");
    require(std::abs(rectLines.at<float>(rectLines.rows - 1, 2) - (0.5 * curved.width + 0.6 * curved.f)) < 1e-2,
            "Undistorted end X mismatch");

    // 3. Load 3.75GB BlocksExchange XML (streaming stop at </Photogroups>)
#ifdef _WIN32
    const std::string xmlPath = "F:/data_processed/UAVD4L/uvad4l_in.xml";
#else
    const std::string xmlPath = "/media/lxt/T9/data_processed/UAVD4L/uvad4l_in.xml";
#endif
    const auto t0 = std::chrono::steady_clock::now();
    const CalibrationSet xmlCal = loadCalibrationFile(xmlPath);
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    require(elapsedMs < 2000, "XML calibration loading took too long");
    CameraCalibration resolvedXml;
    require(xmlCal.resolve("DJI_20231207152043_0001_W.JPG", 4056, 3040, resolvedXml),
            "Failed to resolve UAVD4L XML image");
    require(std::abs(resolvedXml.f - 2892.4023242774451) < 1e-6, "XML focal mismatch");
    require(std::abs(resolvedXml.cx - (-7.1470403938659901)) < 1e-6, "XML cx mismatch");
    require(std::abs(resolvedXml.cy - 21.465031105681177) < 1e-6, "XML cy mismatch");
    require(std::abs(resolvedXml.k3 - (-0.025192508916692873)) < 1e-9, "XML k3 mismatch");
    require(std::abs(resolvedXml.p1 - (-0.00048760620809785391)) < 1e-9, "XML p1 mismatch");
    std::cout << "XML calibration parsed in " << elapsedMs << " ms (" << xmlCal.sensors.size() << " sensor)\n";

    // 4. Load city_1.calibration.json
#ifdef _WIN32
    const std::string jsonPath = "F:/lxt2023/software/3Dline_reconstruction/data/city_1/city_1.calibration.json";
#else
    const std::string jsonPath = "/media/lxt/T9/lxt2023/software/3Dline_reconstruction/data/city_1/city_1.calibration.json";
#endif
    const CalibrationSet jsonCal = loadCalibrationFile(jsonPath);
    CameraCalibration resolvedJson;
    require(jsonCal.resolve("HIGH_Z250_S0000_NADIR.png", 9000, 6000, resolvedJson),
            "Failed to resolve city_1 JSON image");
    require(std::abs(resolvedJson.f - 11824.418502029293) < 1e-6, "JSON focal mismatch");

    std::cout << "PASS: CameraCalibration round-trip, line splitting, XML & JSON loading\n";
    return 0;
}
