#pragma once

#include "geom_filter/BoundsAndCamera.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <opencv2/core.hpp>

struct LocalDepthPlaneResult
{
    float minDepth = 99999.0f;
    float maxDepth = 0.0f;
    float predDepth = 0.0f;
    float planeMad = 0.0f;
    float isSmooth = 0.0f;
};

/**
 * Fits a robust local 2D->inverse-depth Huber-IRLS plane around (qx, qy) over KNN SfM points
 * to produce a tight focal-normalized depth corridor on genuine flat/gentle smooth surfaces
 * (roofs/roads) and a full untrimmed fallback corridor on steep facades and discontinuities.
 */
inline LocalDepthPlaneResult computeLocalPlaneDepthRange(
    float qx,
    float qy,
    int supportNum,
    const float* spacepoints,
    const int* knnIds,
    const float* CM,
    float maxImgDim = 0.0f)
{
    LocalDepthPlaneResult fallback;
    if (!spacepoints || !knnIds || !CM || supportNum <= 0 ||
        !std::isfinite(qx) || !std::isfinite(qy))
        return fallback;
    const double fEff = computeFocalLengthPx(CM);
    const double alpha = std::clamp(2900.0 / fEff, 0.25, 1.5);

    struct DepthSample
    {
        double du;
        double dv;
        double w;
    };

    std::vector<DepthSample> samples;
    std::vector<double> depths;
    samples.reserve(static_cast<size_t>(supportNum));
    depths.reserve(static_cast<size_t>(supportNum));

    for (int j = 0; j < supportNum; ++j)
    {
        const int ptId = knnIds[j];
        if (ptId < 0)
            continue;
        const int idx3 = ptId * 3;
        const double X = static_cast<double>(spacepoints[idx3 + 0]);
        const double Y = static_cast<double>(spacepoints[idx3 + 1]);
        const double Z = static_cast<double>(spacepoints[idx3 + 2]);
        if (!std::isfinite(X) || !std::isfinite(Y) || !std::isfinite(Z))
            continue;

        const double w = static_cast<double>(CM[8]) * X + static_cast<double>(CM[9]) * Y +
                         static_cast<double>(CM[10]) * Z + static_cast<double>(CM[11]);
        if (!(w > 1e-4) || !std::isfinite(w))
            continue;

        const double u = (static_cast<double>(CM[0]) * X + static_cast<double>(CM[1]) * Y +
                          static_cast<double>(CM[2]) * Z + static_cast<double>(CM[3])) / w;
        const double v = (static_cast<double>(CM[4]) * X + static_cast<double>(CM[5]) * Y +
                          static_cast<double>(CM[6]) * Z + static_cast<double>(CM[7])) / w;
        if (!std::isfinite(u) || !std::isfinite(v))
            continue;

        samples.push_back({u - static_cast<double>(qx), v - static_cast<double>(qy), w});
        depths.push_back(w);
    }

    const int n = static_cast<int>(depths.size());
    if (n == 0)
        return fallback;

    std::sort(depths.begin(), depths.end());
    if (n < 6)
    {
        fallback.minDepth = std::max(1e-3f, static_cast<float>(0.85 * depths.front()));
        fallback.maxDepth = static_cast<float>(1.15 * depths.back());
        fallback.predDepth = static_cast<float>(depths[n / 2]);
        return fallback;
    }

    const int loTrim = (n >= 8) ? 1 : 0;
    const double dLo = depths[loTrim];
    const double dHi = depths[n - 1 - loTrim];
    const double dMed = depths[n / 2];

    // Full untrimmed envelope on non-smooth regions protects steep facades, eaves, and spires.
    fallback.minDepth = std::max(1e-3f, static_cast<float>(0.85 * depths.front()));
    fallback.maxDepth = static_cast<float>(1.15 * depths.back());
    fallback.predDepth = static_cast<float>(dMed);
    fallback.planeMad = static_cast<float>(0.5 * (dHi - dLo));
    fallback.isSmooth = 0.0f;

    if (n < 8)
        return fallback;

    double muU = 0.0, muV = 0.0;
    for (const auto& s : samples)
    {
        muU += s.du;
        muV += s.dv;
    }
    muU /= static_cast<double>(n);
    muV /= static_cast<double>(n);

    double varU = 0.0, varV = 0.0;
    for (const auto& s : samples)
    {
        const double du = s.du - muU;
        const double dv = s.dv - muV;
        varU += du * du;
        varV += dv * dv;
    }
    varU /= static_cast<double>(n);
    varV /= static_cast<double>(n);
    const double sc = std::sqrt(varU) + std::sqrt(varV);
    if (!std::isfinite(sc) || !(sc > 1.0) || std::hypot(muU, muV) > 1.5 * sc)
        return fallback;

    // Continuously adapt 2D smooth-plane activation to measured SfM sparsity.
    double effMaxDim = static_cast<double>(maxImgDim);
    if (!(effMaxDim > 0.0))
    {
        const cv::Vec3d m1(CM[0], CM[1], CM[2]);
        const cv::Vec3d m2(CM[4], CM[5], CM[6]);
        const cv::Vec3d m3(CM[8], CM[9], CM[10]);
        const double n3sq = m3.dot(m3);
        const double cx = (n3sq > 1e-18) ? (std::abs(m1.dot(m3)) / n3sq) : 2000.0;
        const double cy = (n3sq > 1e-18) ? (std::abs(m2.dot(m3)) / n3sq) : 1500.0;
        effMaxDim = std::max(1000.0, 2.0 * std::max(cx, cy));
    }
    const double sNorm = sc / effMaxDim;
    // Do not fit a tight 2D smooth plane over sparse 15-NN neighborhoods that span whole buildings.
    if (sc > 140.0 || (maxImgDim > 0.0f && sNorm > 0.020))
        return fallback;

    // Fit inverse depth rho(x, y) = c0*x + c1*y + c2 (exact linear under perspective for any 3D plane).
    std::vector<double> weights(static_cast<size_t>(n), 1.0);
    std::vector<double> residuals(static_cast<size_t>(n), 0.0);
    cv::Vec3d coef(0.0, 0.0, 1.0 / dMed);
    double wHat = dMed;
    double mad = 0.0;
    bool ok = true;

    for (int iter = 0; iter < 3; ++iter)
    {
        cv::Matx33d M = cv::Matx33d::zeros();
        cv::Vec3d rhs = cv::Vec3d::zeros();
        for (int k = 0; k < n; ++k)
        {
            const double x = samples[k].du / sc;
            const double y = samples[k].dv / sc;
            const double wt = weights[k];
            const double rhoK = 1.0 / samples[k].w;

            M(0, 0) += wt * x * x;
            M(0, 1) += wt * x * y;
            M(0, 2) += wt * x;
            M(1, 1) += wt * y * y;
            M(1, 2) += wt * y;
            M(2, 2) += wt;

            rhs[0] += wt * x * rhoK;
            rhs[1] += wt * y * rhoK;
            rhs[2] += wt * rhoK;
        }
        M(1, 0) = M(0, 1);
        M(2, 0) = M(0, 2);
        M(2, 1) = M(1, 2);

        const double det = cv::determinant(M);
        const double trace = M(0, 0) + M(1, 1) + M(2, 2);
        if (!std::isfinite(det) || !std::isfinite(trace) || !(trace > 0.0) ||
            std::abs(det) <= 1e-6 * trace * trace * trace / 27.0)
        {
            ok = false;
            break;
        }

        if (!cv::solve(M, rhs, coef, cv::DECOMP_LU) ||
            !std::isfinite(coef[0]) || !std::isfinite(coef[1]) || !std::isfinite(coef[2]) ||
            !(coef[2] > 1e-6))
        {
            ok = false;
            break;
        }

        wHat = 1.0 / coef[2];
        for (int k = 0; k < n; ++k)
        {
            const double x = samples[k].du / sc;
            const double y = samples[k].dv / sc;
            const double predRho = coef[0] * x + coef[1] * y + coef[2];
            if (!std::isfinite(predRho) || !(predRho > 1e-6))
            {
                ok = false;
                break;
            }
            residuals[k] = std::abs(samples[k].w - (1.0 / predRho));
        }
        if (!ok)
            break;

        std::vector<double> sortedRes = residuals;
        const size_t midIdx = sortedRes.size() / 2;
        std::nth_element(sortedRes.begin(), sortedRes.begin() + midIdx, sortedRes.end());
        mad = sortedRes[midIdx];
        if (!std::isfinite(mad))
        {
            ok = false;
            break;
        }

        const double scaleMad = 1.5 * std::max(mad, 1e-5);
        for (int k = 0; k < n; ++k)
            weights[k] = 1.0 / std::max(1.0, residuals[k] / scaleMad);
    }

    double q85 = std::numeric_limits<double>::infinity();
    double q93 = std::numeric_limits<double>::infinity();
    double secondMaxRes = std::numeric_limits<double>::infinity();
    double gradRho = 0.0;
    double tanTilt = std::numeric_limits<double>::infinity();
    double slopeDepthSpan = std::numeric_limits<double>::infinity();
    if (ok && !residuals.empty())
    {
        std::vector<double> sortedAll = residuals;
        const size_t q85Idx = static_cast<size_t>(0.85 * static_cast<double>(sortedAll.size() - 1));
        const size_t q93Idx = static_cast<size_t>(0.93 * static_cast<double>(sortedAll.size() - 1));
        const size_t smIdx = (sortedAll.size() >= 2) ? (sortedAll.size() - 2) : (sortedAll.size() - 1);
        std::nth_element(sortedAll.begin(), sortedAll.begin() + q85Idx, sortedAll.end());
        q85 = sortedAll[q85Idx];
        std::nth_element(sortedAll.begin() + q85Idx, sortedAll.begin() + q93Idx, sortedAll.end());
        q93 = sortedAll[q93Idx];
        std::nth_element(sortedAll.begin() + q93Idx, sortedAll.begin() + smIdx, sortedAll.end());
        secondMaxRes = sortedAll[smIdx];

        gradRho = std::hypot(coef[0], coef[1]);
        tanTilt = fEff * gradRho / (sc * coef[2]);
        slopeDepthSpan = gradRho / (coef[2] * coef[2]);
    }

    if (ok && std::isfinite(wHat) && std::isfinite(mad) && std::isfinite(q85) && std::isfinite(q93) &&
        std::isfinite(secondMaxRes) && std::isfinite(tanTilt) && std::isfinite(slopeDepthSpan) &&
        mad < 0.008 * alpha * dMed &&
        q85 < std::max(4.5 * mad, 0.018 * alpha * dMed) &&
        q85 < 0.030 * dMed &&
        q93 < std::max(6.0 * mad, 0.028 * alpha * dMed) &&
        q93 < 0.045 * dMed &&
        secondMaxRes < std::max(7.0 * mad, 0.032 * alpha * dMed) &&
        secondMaxRes < 0.050 * dMed &&
        tanTilt < 1.80 &&
        slopeDepthSpan < 0.055 * alpha * dMed &&
        wHat >= 0.98 * dLo && wHat <= 1.02 * dHi)
    {
        const double hw = std::min(0.025 * wHat, std::max({3.5 * mad, 0.010 * std::max(1.0, alpha) * wHat, 0.35 * slopeDepthSpan}));
        LocalDepthPlaneResult res;
        res.minDepth = std::max(1e-3f, static_cast<float>(wHat - hw));
        res.maxDepth = static_cast<float>(wHat + hw);
        res.predDepth = static_cast<float>(wHat);
        res.planeMad = static_cast<float>(mad);
        res.isSmooth = 1.0f;
        return res;
    }

    return fallback;
}

/**
 * Exact perspective hyperbolic interpolation of depth along a projected 3D segment [P1, P2]
 * evaluated at screen-space point (mx, my).
 */
inline double computeSegmentDepthAt2DPoint(
    const float* P,
    const cv::Vec3d& P1,
    const cv::Vec3d& P2,
    double mx,
    double my)
{
    if (!P || !std::isfinite(mx) || !std::isfinite(my))
        return std::numeric_limits<double>::quiet_NaN();

    const double w1 = static_cast<double>(P[8]) * P1[0] + static_cast<double>(P[9]) * P1[1] +
                      static_cast<double>(P[10]) * P1[2] + static_cast<double>(P[11]);
    const double w2 = static_cast<double>(P[8]) * P2[0] + static_cast<double>(P[9]) * P2[1] +
                      static_cast<double>(P[10]) * P2[2] + static_cast<double>(P[11]);
    if (!(w1 > 1e-3) || !(w2 > 1e-3) || !std::isfinite(w1) || !std::isfinite(w2))
        return std::numeric_limits<double>::quiet_NaN();

    const double u1 = (static_cast<double>(P[0]) * P1[0] + static_cast<double>(P[1]) * P1[1] +
                       static_cast<double>(P[2]) * P1[2] + static_cast<double>(P[3])) / w1;
    const double v1 = (static_cast<double>(P[4]) * P1[0] + static_cast<double>(P[5]) * P1[1] +
                       static_cast<double>(P[6]) * P1[2] + static_cast<double>(P[7])) / w1;
    const double u2 = (static_cast<double>(P[0]) * P2[0] + static_cast<double>(P[1]) * P2[1] +
                       static_cast<double>(P[2]) * P2[2] + static_cast<double>(P[3])) / w2;
    const double v2 = (static_cast<double>(P[4]) * P2[0] + static_cast<double>(P[5]) * P2[1] +
                       static_cast<double>(P[6]) * P2[2] + static_cast<double>(P[7])) / w2;

    const double dx = u2 - u1;
    const double dy = v2 - v1;
    const double len2 = dx * dx + dy * dy;
    const double s = (len2 > 1e-12)
        ? std::clamp(((mx - u1) * dx + (my - v1) * dy) / len2, 0.0, 1.0)
        : 0.5;
    const double denom = (1.0 - s) * w2 + s * w1;
    if (!(denom > 1e-6) || !std::isfinite(denom))
        return std::numeric_limits<double>::quiet_NaN();
    const double w = (w1 * w2) / denom;
    return std::isfinite(w) ? w : std::numeric_limits<double>::quiet_NaN();
}

inline bool shouldDropByMultiViewDepthPlane(
    std::vector<double>& signedRelErrs,
    std::vector<double>& zScores,
    int nValidObs,
    double focalAlpha = 1.0)
{
    if (signedRelErrs.size() != zScores.size())
        return false;
    const int nSmooth = static_cast<int>(signedRelErrs.size());
    if (nSmooth < 3 || nSmooth * 4 < nValidObs)
        return false;

    const double alpha = std::clamp(focalAlpha, 0.25, 1.5);
    const size_t midIdx = static_cast<size_t>(nSmooth) / 2;
    std::nth_element(signedRelErrs.begin(), signedRelErrs.begin() + midIdx, signedRelErrs.end());
    const double medSre = signedRelErrs[midIdx];
    std::nth_element(zScores.begin(), zScores.begin() + midIdx, zScores.end());
    const double medZ = zScores[midIdx];

    if (!std::isfinite(medSre) || !std::isfinite(medZ) || medSre == 0.0)
        return false;

    int sameSignCount = 0;
    for (double sre : signedRelErrs)
    {
        if ((medSre > 0.0 && sre > 0.0) || (medSre < 0.0 && sre < 0.0))
            ++sameSignCount;
    }
    const double signCons = static_cast<double>(sameSignCount) / static_cast<double>(nSmooth);

    // Tier 1: standard smooth-surface consistency (>=50% smooth views, either sign)
    if (nSmooth * 2 >= nValidObs)
        return signCons >= 0.75 && std::abs(medSre) > 0.010 * alpha && medZ > 3.0;

    // Tier 2: oblique-occluded urban canyon (>=25% unimodal smooth views, strictly floating in front)
    return medSre < -0.011 * alpha && signCons >= 0.90 && medZ > 4.5;
}
