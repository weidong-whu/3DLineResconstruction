#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <opencv2/core.hpp>

/**
 * 3D local horizontal-surface consistency check for near-horizontal lines (pitch < 20 deg).
 * Rejects floating/sunken periodic-texture ghosts (e.g., zebra crossings over flat roads)
 * while leaving vertical/tilted facades and 3D-anchored structures untouched.
 */
inline bool shouldDropBy3DHorizontalSurface(
    const cv::Vec3d& P1,
    const cv::Vec3d& P2,
    double d3Min,
    const float* sfmPts,
    const int* xyKnnIds,
    int K,
    double absVerticalSin,
    double medCamAlt,
    double p50SfmDist = 0.0)
{
    const double minD3Gate = (p50SfmDist > 1e-6) ? std::max(0.002 * medCamAlt, std::min(0.0030 * medCamAlt, 0.45 * p50SfmDist)) : (0.002 * medCamAlt);
    const double maxPatchSc = (p50SfmDist > 1e-6) ? std::max(0.065 * medCamAlt, 15.0 * p50SfmDist) : (0.065 * medCamAlt);
    const double minDzGate = (p50SfmDist > 1e-6) ? std::max(0.0025 * medCamAlt, std::min(0.0032 * medCamAlt, 0.50 * p50SfmDist)) : (0.0025 * medCamAlt);
    if (!sfmPts || !xyKnnIds || K < 10 || absVerticalSin >= 0.34202 ||
        !(medCamAlt > 1e-3) || !std::isfinite(medCamAlt) ||
        !std::isfinite(d3Min) || d3Min < minD3Gate)
        return false;

    const cv::Vec3d ptsQ[3] = {P1, 0.5 * (P1 + P2), P2};
    int flatCnt = 0;
    double dzs[3] = {0.0, 0.0, 0.0};
    double zScores[3] = {0.0, 0.0, 0.0};

    std::vector<double> dxv, dyv, zv, wt, res;
    dxv.reserve(static_cast<size_t>(K));
    dyv.reserve(static_cast<size_t>(K));
    zv.reserve(static_cast<size_t>(K));

    for (int s = 0; s < 3; ++s)
    {
        const double qx = ptsQ[s][0];
        const double qy = ptsQ[s][1];
        const double qz = ptsQ[s][2];
        const int* ids = xyKnnIds + s * K;

        dxv.clear();
        dyv.clear();
        zv.clear();
        double sumDx = 0.0, sumDy = 0.0;
        for (int k = 0; k < K; ++k)
        {
            const int pid = ids[k];
            if (pid < 0)
                continue;
            const float* p = sfmPts + pid * 3;
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                continue;
            const double dx = static_cast<double>(p[0]) - qx;
            const double dy = static_cast<double>(p[1]) - qy;
            dxv.push_back(dx);
            dyv.push_back(dy);
            zv.push_back(static_cast<double>(p[2]));
            sumDx += dx;
            sumDy += dy;
        }
        const int m = static_cast<int>(zv.size());
        if (m < 10)
            continue;

        const double meanDx = sumDx / static_cast<double>(m);
        const double meanDy = sumDy / static_cast<double>(m);
        double varX = 0.0, varY = 0.0;
        for (int k = 0; k < m; ++k)
        {
            const double cx = dxv[k] - meanDx;
            const double cy = dyv[k] - meanDy;
            varX += cx * cx;
            varY += cy * cy;
        }
        const double sc = std::sqrt(varX / static_cast<double>(m)) + std::sqrt(varY / static_cast<double>(m));
        if (!std::isfinite(sc) || sc < 1e-5 || sc > maxPatchSc || std::hypot(meanDx, meanDy) > 1.5 * sc)
            continue;

        wt.assign(static_cast<size_t>(m), 1.0);
        res.assign(static_cast<size_t>(m), 0.0);
        cv::Vec3d coef(0.0, 0.0, 0.0);
        double mad = 0.0;
        bool ok = true;

        for (int iter = 0; iter < 2; ++iter)
        {
            cv::Matx33d M = cv::Matx33d::zeros();
            cv::Vec3d rhs = cv::Vec3d::zeros();
            for (int k = 0; k < m; ++k)
            {
                const double x = dxv[k] / sc;
                const double y = dyv[k] / sc;
                const double wk = wt[k];
                const double zk = zv[k];
                M(0, 0) += wk * x * x;
                M(0, 1) += wk * x * y;
                M(0, 2) += wk * x;
                M(1, 1) += wk * y * y;
                M(1, 2) += wk * y;
                M(2, 2) += wk;
                rhs[0] += wk * x * zk;
                rhs[1] += wk * y * zk;
                rhs[2] += wk * zk;
            }
            M(1, 0) = M(0, 1);
            M(2, 0) = M(0, 2);
            M(2, 1) = M(1, 2);

            const double det = cv::determinant(M);
            const double tr = M(0, 0) + M(1, 1) + M(2, 2);
            if (!std::isfinite(det) || !std::isfinite(tr) || !(tr > 0.0) ||
                std::abs(det) <= 1e-6 * tr * tr * tr / 27.0)
            {
                ok = false;
                break;
            }
            if (!cv::solve(M, rhs, coef, cv::DECOMP_LU) ||
                !std::isfinite(coef[0]) || !std::isfinite(coef[1]) || !std::isfinite(coef[2]))
            {
                ok = false;
                break;
            }
            for (int k = 0; k < m; ++k)
            {
                const double x = dxv[k] / sc;
                const double y = dyv[k] / sc;
                res[k] = std::abs(zv[k] - (coef[0] * x + coef[1] * y + coef[2]));
            }
            std::vector<double> sortedRes = res;
            const size_t midIdx = sortedRes.size() / 2;
            std::nth_element(sortedRes.begin(), sortedRes.begin() + midIdx, sortedRes.end());
            mad = sortedRes[midIdx];
            const double scaleMad = 1.5 * std::max(mad, 1e-5);
            for (int k = 0; k < m; ++k)
                wt[k] = 1.0 / std::max(1.0, res[k] / scaleMad);
        }
        if (!ok || !std::isfinite(mad))
            continue;

        const double gradZ = std::hypot(coef[0], coef[1]) / sc;
        if (!std::isfinite(gradZ) || gradZ > 0.70)
            continue;

        std::vector<double> sortedAll = res;
        const size_t q85Idx = static_cast<size_t>(0.85 * static_cast<double>(sortedAll.size() - 1));
        const size_t q90Idx = static_cast<size_t>(0.90 * static_cast<double>(sortedAll.size() - 1));
        std::nth_element(sortedAll.begin(), sortedAll.begin() + q85Idx, sortedAll.end());
        const double q85 = sortedAll[q85Idx];
        std::nth_element(sortedAll.begin() + q85Idx, sortedAll.begin() + q90Idx, sortedAll.end());
        const double q90 = sortedAll[q90Idx];

        if (mad < 0.002 * medCamAlt && q85 < 0.005 * medCamAlt &&
            q85 < std::max(5.0 * mad, 0.0018 * medCamAlt) &&
            q90 < 0.010 * medCamAlt)
        {
            const double dz = qz - coef[2];
            const double sigma = std::max(mad, 0.0005 * medCamAlt);
            dzs[flatCnt] = dz;
            zScores[flatCnt] = std::abs(dz) / sigma;
            ++flatCnt;
        }
    }

    if (flatCnt < 2)
        return false;

    bool allPos = true, allNeg = true;
    double minAbsDz = std::numeric_limits<double>::infinity();
    for (int i = 0; i < flatCnt; ++i)
    {
        if (dzs[i] <= 0.0) allPos = false;
        if (dzs[i] >= 0.0) allNeg = false;
        minAbsDz = std::min(minAbsDz, std::abs(dzs[i]));
    }
    if (!(allPos || allNeg) || !(minAbsDz > minDzGate))
        return false;

    std::sort(zScores, zScores + flatCnt);
    const double medZ = (flatCnt == 2) ? 0.5 * (zScores[0] + zScores[1]) : zScores[1];
    return medZ > 4.0;
}
