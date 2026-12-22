#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <opencv2/core.hpp>

inline bool computeScaleInvariantBounds(
    std::vector<double>& xs,
    std::vector<double>& ys,
    std::vector<double>& zs,
    double& minX, double& maxX,
    double& minY, double& maxY,
    double& minZ, double& maxZ)
{
    const size_t n = xs.size();
    if (n < 10 || ys.size() != n || zs.size() != n)
        return false;

    const size_t loIdx = static_cast<size_t>(0.005 * static_cast<double>(n - 1));
    const size_t hiIdx = static_cast<size_t>(0.995 * static_cast<double>(n - 1));
    auto qLoHi = [loIdx, hiIdx](std::vector<double>& v, double& loVal, double& hiVal) {
        std::nth_element(v.begin(), v.begin() + loIdx, v.end());
        loVal = v[loIdx];
        std::nth_element(v.begin() + loIdx + 1, v.begin() + hiIdx, v.end());
        hiVal = v[hiIdx];
    };

    double x005 = 0.0, x995 = 0.0, y005 = 0.0, y995 = 0.0, z005 = 0.0, z995 = 0.0;
    qLoHi(xs, x005, x995);
    qLoHi(ys, y005, y995);
    qLoHi(zs, z005, z995);

    const double spanXY = std::hypot(x995 - x005, y995 - y005);
    const double spanZ = std::max(0.0, z995 - z005);
    const double padXY = std::max(1e-3, 0.08 * spanXY);
    const double padZ = std::max(1e-3, 0.10 * std::max(spanZ, 0.10 * spanXY));

    const size_t loExtIdx = static_cast<size_t>(0.0005 * static_cast<double>(n - 1));
    const size_t hiExtIdx = static_cast<size_t>(0.9995 * static_cast<double>(n - 1));
    auto qExtLoHi = [loExtIdx, hiExtIdx](std::vector<double>& v, double& loVal, double& hiVal) {
        std::nth_element(v.begin(), v.begin() + loExtIdx, v.end());
        loVal = v[loExtIdx];
        std::nth_element(v.begin() + loExtIdx + 1, v.begin() + hiExtIdx, v.end());
        hiVal = v[hiExtIdx];
    };
    double x0005 = x005, x9995 = x995;
    double y0005 = y005, y9995 = y995;
    double z0005 = z005, z9995 = z995;
    qExtLoHi(xs, x0005, x9995);
    qExtLoHi(ys, y0005, y9995);
    qExtLoHi(zs, z0005, z9995);

    minX = std::min(x005 - padXY, x0005 - 0.5 * padXY);
    maxX = std::max(x995 + padXY, x9995 + 0.5 * padXY);
    minY = std::min(y005 - padXY, y0005 - 0.5 * padXY);
    maxY = std::max(y995 + padXY, y9995 + 0.5 * padXY);
    minZ = std::min(z005 - padZ, z0005 - 0.5 * padZ);
    maxZ = std::max(z995 + padZ, z9995 + 0.5 * padZ);
    return std::isfinite(minX) && std::isfinite(maxX) &&
           std::isfinite(minY) && std::isfinite(maxY) &&
           std::isfinite(minZ) && std::isfinite(maxZ);
}

inline double computeMedianCamStep(const std::vector<cv::Vec3d>& camCenters)
{
    const size_t n = camCenters.size();
    if (n < 2)
        return 0.0;

    const size_t stride = std::max<size_t>(1, n / 2000);
    std::vector<double> nnDists;
    nnDists.reserve((n + stride - 1) / stride);

    for (size_t i = 0; i < n; i += stride)
    {
        const cv::Vec3d& ci = camCenters[i];
        double best2 = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < n; ++j)
        {
            if (i == j)
                continue;
            const cv::Vec3d d = camCenters[j] - ci;
            const double d2 = d.dot(d);
            if (std::isfinite(d2) && d2 < best2)
                best2 = d2;
        }
        if (std::isfinite(best2))
            nnDists.push_back(std::sqrt(best2));
    }

    if (nnDists.empty())
        return 0.0;
    const size_t mid = nnDists.size() / 2;
    std::nth_element(nnDists.begin(), nnDists.begin() + mid, nnDists.end());
    return nnDists[mid];
}

inline double computeMaxPerpFromAxis(const std::vector<cv::Vec3d>& centers)
{
    const size_t n = centers.size();
    if (n < 2)
        return 0.0;

    double bestD2 = -1.0;
    size_t aIdx = 0, bIdx = 1;
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = i + 1; j < n; ++j)
        {
            const cv::Vec3d d = centers[j] - centers[i];
            const double d2 = d.dot(d);
            if (std::isfinite(d2) && d2 > bestD2)
            {
                bestD2 = d2;
                aIdx = i;
                bIdx = j;
            }
        }
    }

    if (!(bestD2 > 1e-18) || !std::isfinite(bestD2))
        return 0.0;

    const double len = std::sqrt(bestD2);
    const cv::Vec3d axis = (centers[bIdx] - centers[aIdx]) * (1.0 / len);
    double maxPerp = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        const cv::Vec3d v = centers[i] - centers[aIdx];
        const cv::Vec3d perp = v - v.dot(axis) * axis;
        const double pd = cv::norm(perp);
        if (std::isfinite(pd) && pd > maxPerp)
            maxPerp = pd;
    }
    return maxPerp;
}

inline cv::Vec3d computeCameraOpticalAxis(const float* CM)
{
    if (!CM)
        return cv::Vec3d(0.0, 0.0, 0.0);
    const cv::Vec3d m3(CM[8], CM[9], CM[10]);
    const double n = cv::norm(m3);
    if (!(n > 1e-9) || !std::isfinite(n))
        return cv::Vec3d(0.0, 0.0, 0.0);
    return m3 * (1.0 / n);
}

inline bool isViewDirectionCompatible(
    const cv::Vec3d& camAxis,
    const std::vector<cv::Vec3d>& obsAxes,
    double minCos = 0.819152)
{
    if (obsAxes.empty() || !(cv::norm(camAxis) > 1e-6))
        return true;
    for (const cv::Vec3d& a : obsAxes)
    {
        if (cv::norm(a) > 1e-6 && camAxis.dot(a) >= minCos)
            return true;
    }
    return false;
}

inline double computeFocalLengthPx(const float* CM)
{
    if (!CM)
        return 2900.0;
    const cv::Vec3d m1(CM[0], CM[1], CM[2]);
    const cv::Vec3d m2(CM[4], CM[5], CM[6]);
    const cv::Vec3d m3(CM[8], CM[9], CM[10]);
    const double n3sq = m3.dot(m3);
    if (!(n3sq > 1e-18) || !std::isfinite(n3sq))
        return 2900.0;
    const double fx = cv::norm(m1.cross(m3)) / n3sq;
    const double fy = cv::norm(m2.cross(m3)) / n3sq;
    const double fEff = 0.5 * (fx + fy);
    if (!(fEff > 100.0) || !std::isfinite(fEff))
        return 2900.0;
    return fEff;
}

inline double computeFocalDepthScale(const float* CM)
{
    return std::clamp(2900.0 / computeFocalLengthPx(CM), 0.25, 1.5);
}
