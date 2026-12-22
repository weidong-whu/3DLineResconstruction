#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <unordered_map>
#include <vector>

struct CameraCalibration
{
    int width = 0;
    int height = 0;
    double f = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double b1 = 0.0;
    double b2 = 0.0;
    double k1 = 0.0;
    double k2 = 0.0;
    double k3 = 0.0;
    double k4 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;

    bool valid() const;

    // Forward projection from ideal normalized coordinates (x, y) = (Xc/Zc, Yc/Zc)
    // to Metashape pixel coordinates [0, width] x [0, height].
    void distortNormalizedToMetashapePixel(double x, double y, double& u_ms, double& v_ms) const;

    // Inverse undistortion from Metashape pixel coordinates (u_ms, v_ms)
    // to centered rectified pinhole coordinates matching K(f, width/2, height/2).
    bool undistortMetashapePixel(double u_ms, double v_ms, double& u_rect, double& v_rect) const;
};

struct CalibrationSet
{
    std::vector<CameraCalibration> sensors;
    std::unordered_map<std::string, int> pathToSensor;
    std::unordered_map<std::string, int> nameToSensor;
    std::unordered_map<std::string, int> stemToSensor;

    bool resolve(const std::string& imageName, int width, int height, CameraCalibration& out) const;
};

CalibrationSet loadCalibrationFile(const std::string& path);

// Undistort raw 2D line segments (N x 7 CV_32FC1 in OpenCV pixel coordinates)
// into centered rectified pinhole coordinates. Splits long curved segments.
void undistortImageLines(const cv::Mat& rawLines, const CameraCalibration& calib, cv::Mat& outLines);
