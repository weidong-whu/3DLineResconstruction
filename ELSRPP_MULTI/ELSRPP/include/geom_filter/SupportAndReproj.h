#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <opencv2/core.hpp>

inline double computeLineReprojErrorPx(
    const float* P,
    const cv::Vec3d& P1,
    const cv::Vec3d& P2,
    const float* line2d)
{
    const double z1 = static_cast<double>(P[8]) * P1[0] + static_cast<double>(P[9]) * P1[1] +
                      static_cast<double>(P[10]) * P1[2] + static_cast<double>(P[11]);
    const double z2 = static_cast<double>(P[8]) * P2[0] + static_cast<double>(P[9]) * P2[1] +
                      static_cast<double>(P[10]) * P2[2] + static_cast<double>(P[11]);
    if (!(z1 > 1e-3) || !(z2 > 1e-3) || !std::isfinite(z1) || !std::isfinite(z2))
        return std::numeric_limits<double>::infinity();

    const double u1 = (static_cast<double>(P[0]) * P1[0] + static_cast<double>(P[1]) * P1[1] +
                       static_cast<double>(P[2]) * P1[2] + static_cast<double>(P[3])) / z1;
    const double v1 = (static_cast<double>(P[4]) * P1[0] + static_cast<double>(P[5]) * P1[1] +
                       static_cast<double>(P[6]) * P1[2] + static_cast<double>(P[7])) / z1;
    const double u2 = (static_cast<double>(P[0]) * P2[0] + static_cast<double>(P[1]) * P2[1] +
                       static_cast<double>(P[2]) * P2[2] + static_cast<double>(P[3])) / z2;
    const double v2 = (static_cast<double>(P[4]) * P2[0] + static_cast<double>(P[5]) * P2[1] +
                       static_cast<double>(P[6]) * P2[2] + static_cast<double>(P[7])) / z2;

    const double dx = u2 - u1;
    const double dy = v2 - v1;
    const double denom = std::hypot(dx, dy);
    if (!(denom > 1e-6) || !std::isfinite(denom))
        return std::numeric_limits<double>::infinity();

    const double d1 = std::abs(dy * (static_cast<double>(line2d[0]) - u1) -
                               dx * (static_cast<double>(line2d[1]) - v1)) / denom;
    const double d2 = std::abs(dy * (static_cast<double>(line2d[2]) - u1) -
                               dx * (static_cast<double>(line2d[3]) - v1)) / denom;
    const double err = 0.5 * (d1 + d2);
    return std::isfinite(err) ? err : std::numeric_limits<double>::infinity();
}

inline bool shouldDropBySfmSupport(
    double dmin,
    double dmed,
    int nValidObs,
    double p50Dmed,
    double medReprojPx = 99.0,
    bool isNonCollinear = false)
{
    if (!(p50Dmed > 1e-6) || !std::isfinite(p50Dmed) ||
        !std::isfinite(dmin) || !std::isfinite(dmed))
        return false;
    if (nValidObs >= 8 && isNonCollinear && std::isfinite(medReprojPx) && medReprojPx <= 1.2)
        return false;
    const double mult = (nValidObs <= 4) ? 5.0 : ((nValidObs <= 7) ? 8.0 : 12.0);
    const double th = mult * p50Dmed;
    return dmed > th && dmin > 0.75 * th;
}

inline bool shouldDropCollinearLowSupport(
    int nValidObs,
    double camPerp,
    double medCamStep,
    double visRatio,
    bool hasSfmDist,
    double dmed,
    double p50Dmed,
    double absVerticalSin = 0.0,
    int nVis = 999)
{
    if (!(medCamStep > 1e-6) || nValidObs > 5)
        return false;
    if (camPerp >= 0.25 * medCamStep)
        return false;
    if (absVerticalSin >= 0.819152 || nVis <= 14)
        return hasSfmDist && p50Dmed > 1e-6 && dmed > 4.0 * p50Dmed;
    return visRatio < 0.22 || (hasSfmDist && p50Dmed > 1e-6 && dmed > 3.0 * p50Dmed);
}

inline bool interpPlaneNormal(
    const cv::Vec3d& C,
    const cv::Vec3d& P1,
    const cv::Vec3d& P2,
    cv::Vec3d& normal)
{
    const cv::Vec3d n = (P1 - C).cross(P2 - C);
    const double nn = cv::norm(n);
    if (!(nn > 1e-12) || !std::isfinite(nn))
        return false;
    normal = n * (1.0 / nn);
    return std::isfinite(normal[0]) && std::isfinite(normal[1]) && std::isfinite(normal[2]);
}

// Returns:
//   2: >= 3 independent projection planes (dihedral sin >= minSinDihedral, ~2 deg)
//   1: >= 2 well-separated independent planes (dihedral sin >= minTwoPlaneSin, ~7 deg) with >= 4 valid cameras
//   0: insufficient / coplanar support
inline int planeSupportTier(
    const cv::Vec3d& P1,
    const cv::Vec3d& P2,
    const cv::Vec3d& C0,
    const cv::Vec3d& C1,
    const std::vector<cv::Vec3d>& supportCenters,
    double minSinDihedral,
    double minTwoPlaneSin = 0.121869,
    double* outMaxPairSin = nullptr)
{
    if (outMaxPairSin)
        *outMaxPairSin = 0.0;
    if (supportCenters.empty())
        return 0;

    cv::Vec3d n0, n1;
    if (!interpPlaneNormal(C0, P1, P2, n0) || !interpPlaneNormal(C1, P1, P2, n1))
        return 0;

    std::vector<cv::Vec3d> allNormals;
    allNormals.reserve(2 + supportCenters.size());
    allNormals.push_back(n0);
    allNormals.push_back(n1);
    for (const cv::Vec3d& ck : supportCenters)
    {
        cv::Vec3d nk;
        if (interpPlaneNormal(ck, P1, P2, nk))
            allNormals.push_back(nk);
    }
    if (allNormals.size() < 3)
        return 0;

    if (cv::norm(n0.cross(n1)) >= minSinDihedral)
    {
        std::vector<cv::Vec3d> chosen = {n0, n1};
        for (size_t k = 2; k < allNormals.size(); ++k)
        {
            bool indep = true;
            for (const cv::Vec3d& m : chosen)
            {
                if (cv::norm(allNormals[k].cross(m)) < minSinDihedral)
                {
                    indep = false;
                    break;
                }
            }
            if (indep)
            {
                chosen.push_back(allNormals[k]);
                if (chosen.size() >= 3)
                    return 2;
            }
        }
    }

    if (allNormals.size() < 4)
        return 0;

    double maxPairSin = 0.0;
    for (size_t i = 0; i < allNormals.size(); ++i)
    {
        for (size_t j = i + 1; j < allNormals.size(); ++j)
        {
            const double s = cv::norm(allNormals[i].cross(allNormals[j]));
            if (s > maxPairSin)
                maxPairSin = s;
        }
    }
    if (outMaxPairSin)
        *outMaxPairSin = maxPairSin;
    return (maxPairSin >= minTwoPlaneSin) ? 1 : 0;
}

inline int countIndependentPlanes(
    const cv::Vec3d& P1,
    const cv::Vec3d& P2,
    const std::vector<cv::Vec3d>& centersList,
    double minSinDihedral)
{
    std::vector<cv::Vec3d> chosen;
    chosen.reserve(centersList.size());
    for (const cv::Vec3d& C : centersList)
    {
        cv::Vec3d n;
        if (!interpPlaneNormal(C, P1, P2, n))
            continue;
        bool indep = true;
        for (const cv::Vec3d& m : chosen)
        {
            if (cv::norm(n.cross(m)) < minSinDihedral)
            {
                indep = false;
                break;
            }
        }
        if (indep)
            chosen.push_back(n);
    }
    return static_cast<int>(chosen.size());
}

// Allow 2-plane (>=7 deg, >=4 cams) fallback ONLY on pure near-nadir scenes (e.g. 03 outer edges)
// or true low-overlap survey boundaries (nVis <= 18 && nVisAll <= 35).
// Strictly block 2-plane tracks inside high-overlap multi-angle interiors (e.g. 01_Shanghai, uavd4l).
inline bool shouldRejectTwoPlaneInterior(
    int planeTier,
    bool allVisNearNadir,
    int nVis,
    int nVisAll)
{
    return (planeTier == 1) && !allVisNearNadir && (nVis > 18 || nVisAll > 35);
}
