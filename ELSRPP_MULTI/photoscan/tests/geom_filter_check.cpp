#include "GeomFilter.h"
#include "SingleImage.h"

#include <cmath>
#include <iostream>
#include <opencv2/flann.hpp>
#include <stdexcept>
#include <vector>

namespace
{
void require(bool condition, const char* msg)
{
    if (!condition)
        throw std::runtime_error(msg);
}
} // namespace

int main() try
{
    // 1. Scale-invariant bounds on a 40-unit arbitrary-scale scene (where old padZ=30 would fail)
    {
        std::vector<double> xs, ys, zs;
        for (int i = 0; i < 200; ++i)
        {
            xs.push_back(-20.0 + 40.0 * (static_cast<double>(i) / 199.0));
            ys.push_back(-15.0 + 30.0 * (static_cast<double>(i) / 199.0));
            zs.push_back(-1.0 + 2.0 * (static_cast<double>(i) / 199.0));
        }
        double minX, maxX, minY, maxY, minZ, maxZ;
        require(computeScaleInvariantBounds(xs, ys, zs, minX, maxX, minY, maxY, minZ, maxZ),
                "computeScaleInvariantBounds failed");
        // spanXY = 50 -> padXY = 4.0, padZ = 0.1 * max(2.0, 5.0) = 0.5 -> maxZ ~ 1.5
        require(maxZ < 2.0 && minZ > -2.0, "Scale-invariant Z bounds too loose");
        // Floating line at z + 10 = 11.0 must be outside bounds
        require(11.0 > maxZ, "Floating point at z+10 should be rejected");
    }

    // 2. Median camera step & collinearity perp distance
    {
        std::vector<cv::Vec3d> strip = {
            {0.0, 0.0, 10.0}, {1.0, 0.0, 10.0}, {2.0, 0.0, 10.0}, {3.0, 0.0, 10.0}
        };
        const double step = computeMedianCamStep(strip);
        require(std::abs(step - 1.0) < 1e-9, "Median step should be 1.0");
        require(computeMaxPerpFromAxis(strip) < 1e-9, "Collinear strip perp should be ~0");

        std::vector<cv::Vec3d> multiStrip = strip;
        multiStrip.emplace_back(1.5, 2.0, 10.0);
        require(computeMaxPerpFromAxis(multiStrip) > 0.25 * step, "Multi-strip perp should exceed 0.25*step");

        require(shouldDropCollinearLowSupport(4, 0.01, step, 0.15, true, 0.05, 0.03),
                "Collinear 4-view low-vis line should be dropped");
        require(!shouldDropCollinearLowSupport(4, 0.5, step, 0.15, true, 0.05, 0.03),
                "Non-collinear 4-view on-surface line should be kept");
    }

    // 3. 2D line reprojection error check
    {
        // P = K [I | 0], f=1000, cx=500, cy=500
        float P[12] = {
            1000.0f, 0.0f, 500.0f, 0.0f,
            0.0f, 1000.0f, 500.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        const cv::Vec3d P1(-1.0, 0.0, 10.0); // projects to (400, 500)
        const cv::Vec3d P2(1.0, 0.0, 10.0);  // projects to (600, 500)
        const float exact2d[4] = {400.0f, 500.0f, 600.0f, 500.0f};
        const float shifted2d[4] = {400.0f, 505.0f, 600.0f, 505.0f};
        require(computeLineReprojErrorPx(P, P1, P2, exact2d) < 1e-6, "Exact projection should have ~0 error");
        require(std::abs(computeLineReprojErrorPx(P, P1, P2, shifted2d) - 5.0) < 1e-5,
                "Shifted line should have 5px error");
    }

    // 4. maxMinPt depth corridor tightening & outlier trimming
    {
        float CM[12] = {
            100.0f, 0.0f, 50.0f, 0.0f,
            0.0f, 100.0f, 50.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        // 15 points: 3 low outliers (1.0), 9 inliers (10.0..12.0), 3 high outliers (50.0)
        std::vector<float> pts(15 * 3, 0.0f);
        std::vector<int> knn(15);
        for (int i = 0; i < 15; ++i)
        {
            knn[i] = i;
            float z = 10.0f + 0.25f * static_cast<float>(i - 3);
            if (i < 3) z = 1.0f;
            if (i >= 12) z = 50.0f;
            pts[i * 3 + 2] = z;
        }
        float outRange[2] = {0.0f, 0.0f};
        maxMinPt(1, 15, pts.data(), knn.data(), CM, outRange);
        // Sorted: 3 at 1.0, indices 3..11 are 10.0..12.0, 3 at 50.0. trim = 3 => dLo=10.0, dHi=12.0
        require(std::abs(outRange[0] - 0.92f * 10.0f) < 1e-4f, "maxMinPt trimmed lower bound mismatch");
        require(std::abs(outRange[1] - 1.08f * 12.0f) < 1e-4f, "maxMinPt trimmed upper bound mismatch");
    }

    // 5. FLANN L2 squared-distance sqrt + adaptive 4.5x/6.5x SfM surface support rule
    {
        cv::Mat samples = (cv::Mat_<float>(3, 3) << 0.0f, 0.0f, 0.0f,
                                                    1.0f, 0.0f, 0.0f,
                                                    2.0f, 0.0f, 0.0f);
        cv::Mat query = (cv::Mat_<float>(1, 3) << 0.0f, 3.0f, 0.0f);
        cv::Mat ids, sqDists;
        cv::flann::Index tree(samples, cv::flann::KDTreeIndexParams(4));
        tree.knnSearch(query, ids, sqDists, 1, cv::flann::SearchParams(32));
        const double dist = std::sqrt(std::max(0.0f, sqDists.at<float>(0, 0)));
        require(std::abs(dist - 3.0) < 1e-5, "FLANN sqrt distance should be 3.0");

        // p50 = 0.03: n<=4 -> 5.0x (0.15); 5..7 -> 8.0x (0.24); n>=8 -> 12.0x (0.36)
        require(shouldDropBySfmSupport(0.13, 0.16, 4, 0.03), "Floating 4-obs line should drop");
        require(!shouldDropBySfmSupport(0.02, 0.16, 4, 0.03), "Endpoint-anchored line should keep");
        require(!shouldDropBySfmSupport(0.13, 0.16, 6, 0.03), "6-obs line below 8x should keep");
        require(shouldDropBySfmSupport(0.20, 0.25, 6, 0.03), "6-obs line above 8x should drop");
        require(!shouldDropBySfmSupport(0.25, 0.32, 10, 0.03), "10-obs line below 12x should keep");
        require(shouldDropBySfmSupport(0.32, 0.38, 10, 0.03), "10-obs line above 12x should drop");
    }

    // 6. computeLocalPlaneDepthRange on sloped smooth roof vs bimodal discontinuity
    {
        float CM[12] = {
            1000.0f, 0.0f, 500.0f, 0.0f,
            0.0f, 1000.0f, 500.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        std::vector<float> pts(15 * 3);
        std::vector<int> knn(15);
        // Grid offsets around (500, 500) on sloped plane z = 10 + 0.01*(u-500) - 0.005*(v-500)
        const float du[15] = {-40,-20,  0, 20, 40,-30,-10, 10, 30,-40,-15, 15, 40,-25, 25};
        const float dv[15] = {-30,-30,-30,-30,-30,  0,  0,  0,  0, 30, 30, 30, 30, 15,-15};
        for (int i = 0; i < 15; ++i)
        {
            knn[i] = i;
            const float u = 500.0f + du[i];
            const float v = 500.0f + dv[i];
            const float noise = (i % 3 == 0 ? 0.008f : (i % 3 == 1 ? -0.007f : 0.002f));
            const float z = 10.0f + 0.01f * du[i] - 0.005f * dv[i] + noise;
            pts[i * 3 + 0] = (u - 500.0f) * z / 1000.0f;
            pts[i * 3 + 1] = (v - 500.0f) * z / 1000.0f;
            pts[i * 3 + 2] = z;
        }
        const LocalDepthPlaneResult res = computeLocalPlaneDepthRange(500.0f, 500.0f, 15, pts.data(), knn.data(), CM);
        require(res.isSmooth > 0.5f, "Sloped roof plane should be detected as smooth");
        require(std::abs(res.predDepth - 10.0f) < 0.02f, "Sloped roof predDepth mismatch");
        require((res.maxDepth - res.minDepth) < 0.50f, "Sloped roof corridor should be tight (<0.50)");

        // Bimodal discontinuity: 8 points at z=10, 7 points at z=14
        for (int i = 0; i < 15; ++i)
        {
            const float u = 500.0f + du[i];
            const float v = 500.0f + dv[i];
            const float z = (i < 8) ? 10.0f : 14.0f;
            pts[i * 3 + 0] = (u - 500.0f) * z / 1000.0f;
            pts[i * 3 + 1] = (v - 500.0f) * z / 1000.0f;
            pts[i * 3 + 2] = z;
        }
        const LocalDepthPlaneResult bi = computeLocalPlaneDepthRange(500.0f, 500.0f, 15, pts.data(), knn.data(), CM);
        require(bi.isSmooth < 0.5f, "Bimodal roof edge must not be marked smooth");
        require(bi.minDepth <= 10.0f && bi.maxDepth >= 14.0f, "Bimodal edge must span both surfaces");
    }

    // 7. computeSegmentDepthAt2DPoint exact perspective hyperbolic interpolation
    {
        float P[12] = {
            1000.0f, 0.0f, 500.0f, 0.0f,
            0.0f, 1000.0f, 500.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        const cv::Vec3d P1(-1.0, 0.0, 5.0);
        const cv::Vec3d P2(1.0, 0.0, 15.0);
        const double wMid = computeSegmentDepthAt2DPoint(P, P1, P2, 500.0, 500.0);
        require(std::abs(wMid - 10.0) < 1e-4, "Perspective hyperbolic depth interpolation mismatch");
    }

    // 8. shouldDropByMultiViewDepthPlane consistency rules
    {
        std::vector<double> ghostSre = {-0.03, -0.025, -0.028, -0.032};
        std::vector<double> ghostZ = {4.0, 5.0, 4.5, 5.0};
        require(shouldDropByMultiViewDepthPlane(ghostSre, ghostZ, 4),
                "Consistent-sign floating ghost should drop");

        std::vector<double> onSre = {-0.002, 0.001, -0.001, 0.002};
        std::vector<double> onZ = {0.5, 0.3, 0.4, 0.5};
        require(!shouldDropByMultiViewDepthPlane(onSre, onZ, 4),
                "On-surface line should keep");

        std::vector<double> mixSre = {-0.02, 0.02, -0.02, 0.02};
        std::vector<double> mixZ = {4.0, 4.0, 4.0, 4.0};
        require(!shouldDropByMultiViewDepthPlane(mixSre, mixZ, 4),
                "Mixed-sign line should keep");

        std::vector<double> fewSre = {-0.03, -0.025};
        std::vector<double> fewZ = {4.0, 5.0};
        require(!shouldDropByMultiViewDepthPlane(fewSre, fewZ, 6),
                "Low smooth-view count (<3) should keep");
    }

    // 9. Focal-length normalization, asymmetric cliff guard, telephoto flat road & urban-canyon Tier 2
    {
        float P_wide[12] = {
            2900.0f, 0.0f, 2000.0f, 0.0f,
            0.0f, 2900.0f, 1500.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        float P_tele[12] = {
            8750.0f, 0.0f, 4500.0f, 0.0f,
            0.0f, 8750.0f, 3000.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        require(std::abs(computeFocalDepthScale(P_wide) - 1.0) < 1e-6, "Wide focal alpha should be 1.0");
        const double alphaTele = computeFocalDepthScale(P_tele);
        require(std::abs(alphaTele - (2900.0 / 8750.0)) < 1e-4, "Telephoto focal alpha mismatch");

        // Asymmetric bimodal cliff (11 pts at z=10, 4 pts at z=14): must NOT be marked smooth
        const float du[15] = {-40,-20,  0, 20, 40,-30,-10, 10, 30,-40,-15, 15, 40,-25, 25};
        const float dv[15] = {-30,-30,-30,-30,-30,  0,  0,  0,  0, 30, 30, 30, 30, 15,-15};
        std::vector<float> pts(15 * 3);
        std::vector<int> knn(15);
        for (int i = 0; i < 15; ++i)
        {
            knn[i] = i;
            const float u = 4500.0f + du[i];
            const float v = 3000.0f + dv[i];
            const float z = (i < 11) ? 10.0f : 14.0f;
            pts[i * 3 + 0] = (u - 4500.0f) * z / 8750.0f;
            pts[i * 3 + 1] = (v - 3000.0f) * z / 8750.0f;
            pts[i * 3 + 2] = z;
        }
        const LocalDepthPlaneResult cliff = computeLocalPlaneDepthRange(4500.0f, 3000.0f, 15, pts.data(), knn.data(), P_tele);
        require(cliff.isSmooth < 0.5f, "Asymmetric cliff must not be marked smooth");
        require(cliff.minDepth <= 10.0f && cliff.maxDepth >= 14.0f, "Asymmetric cliff must span both layers");

        // Telephoto Shanghai flat road (f=8750, z=800, noise~0.2m): tight corridor blocking +3.7m ghost
        for (int i = 0; i < 15; ++i)
        {
            const float u = 4500.0f + du[i];
            const float v = 3000.0f + dv[i];
            const float noise = (i % 3 == 0 ? 0.18f : (i % 3 == 1 ? -0.16f : 0.04f));
            const float z = 800.0f + noise;
            pts[i * 3 + 0] = (u - 4500.0f) * z / 8750.0f;
            pts[i * 3 + 1] = (v - 3000.0f) * z / 8750.0f;
            pts[i * 3 + 2] = z;
        }
        const LocalDepthPlaneResult road = computeLocalPlaneDepthRange(4500.0f, 3000.0f, 15, pts.data(), knn.data(), P_tele);
        require(road.isSmooth > 0.5f, "Telephoto flat road should be marked smooth");
        require((road.maxDepth - road.minDepth) > 14.0f && (road.maxDepth - road.minDepth) < 18.0f,
                "Telephoto flat road frontend corridor should use uniform +/-1% half-width (~16m total at z=800)");

        // shouldDropByMultiViewDepthPlane focal normalization + Tier 2
        std::vector<double> zebra4 = {-0.0046, -0.0046, -0.0046, -0.0046};
        std::vector<double> z7 = {7.0, 7.0, 7.0, 7.0};
        require(shouldDropByMultiViewDepthPlane(zebra4, z7, 4, alphaTele), "Telephoto +3.7m ghost (4/4) should drop");
        require(!shouldDropByMultiViewDepthPlane(zebra4, z7, 4, 1.0), "Wide-angle -0.0046 noise should keep");
        std::vector<double> zebra3 = {-0.0046, -0.0046, -0.0046};
        std::vector<double> z7_3 = {7.0, 7.0, 7.0};
        require(shouldDropByMultiViewDepthPlane(zebra3, z7_3, 10, alphaTele), "Urban-canyon Tier 2 (3/10) should drop");

        // Tall 60m spire (10 pts at z=60 among 10,000 pts in z=[0, 30]) must be preserved by computeScaleInvariantBounds
        std::vector<double> bxs(10010), bys(10010), bzs(10010);
        for (size_t i = 0; i < 10000; ++i)
        {
            bxs[i] = -500.0 + 1000.0 * (static_cast<double>(i % 100) / 99.0);
            bys[i] = -350.0 + 700.0 * (static_cast<double>(i / 100) / 99.0);
            bzs[i] = 30.0 * (static_cast<double>(i % 31) / 30.0);
        }
        for (size_t i = 10000; i < 10010; ++i)
        {
            bxs[i] = -235.0; bys[i] = -20.0; bzs[i] = 60.0;
        }
        double bx0, bx1, by0, by1, bz0, bz1;
        require(computeScaleInvariantBounds(bxs, bys, bzs, bx0, bx1, by0, by1, bz0, bz1), "Spire bounds failed");
        require(bz1 >= 60.0, "Tall 60m spire should not be clipped by computeScaleInvariantBounds");
    }

    // 10. Facade-aware guards, view-dir visibility, high-support sfm_support exemption, and 3D horizontal filter
    {
        float P_tele[12] = {
            8750.0f, 0.0f, 4500.0f, 0.0f,
            0.0f, 8750.0f, 3000.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        const float du[15] = {-120,-60,  0, 60,120,-90,-30, 30, 90,-120,-45, 45,120,-75, 75};
        const float dv[15] = {-100,-100,-100,-100,-100,  0,  0,  0,  0,100,100,100,100, 50,-50};
        std::vector<float> pts(15 * 3);
        std::vector<int> knn(15);
        // Steep oblique facade spanning 30m in depth (inverse depth strictly planar, large tanTilt & span)
        for (int i = 0; i < 15; ++i)
        {
            knn[i] = i;
            const float u = 4500.0f + du[i];
            const float v = 3000.0f + dv[i];
            const float invW = (1.0f / 400.0f) + 0.0000025f * du[i];
            const float z = 1.0f / invW;
            pts[i * 3 + 0] = (u - 4500.0f) * z / 8750.0f;
            pts[i * 3 + 1] = (v - 3000.0f) * z / 8750.0f;
            pts[i * 3 + 2] = z;
        }
        const LocalDepthPlaneResult facade = computeLocalPlaneDepthRange(4500.0f, 3000.0f, 15, pts.data(), knn.data(), P_tele);
        require(facade.isSmooth < 0.5f, "Steep oblique facade must NOT be marked smooth");
        // Verify full untrimmed envelope [0.85 * min, 1.15 * max]
        float minW = 1e9f, maxW = 0.0f;
        for (int i = 0; i < 15; ++i) { minW = std::min(minW, pts[i * 3 + 2]); maxW = std::max(maxW, pts[i * 3 + 2]); }
        require(facade.minDepth <= 0.86f * minW && facade.maxDepth >= 1.14f * maxW,
                "Non-smooth facade fallback must preserve full untrimmed [0.85*min, 1.15*max] envelope");

        // View-direction compatibility
        const cv::Vec3d obsE(0.707107, 0.0, -0.707107);
        const cv::Vec3d obsE2(0.75, 0.05, -0.66);
        const cv::Vec3d nadir(0.0, 0.0, -1.0);
        const cv::Vec3d obsW(-0.707107, 0.0, -0.707107);
        std::vector<cv::Vec3d> obsAxes = {obsE};
        require(isViewDirectionCompatible(obsE2, obsAxes), "Similar oblique-E camera should be compatible");
        require(!isViewDirectionCompatible(nadir, obsAxes), "Nadir camera should NOT be compatible with 45deg oblique-E");
        require(!isViewDirectionCompatible(obsW, obsAxes), "Opposite oblique-W camera should NOT be compatible");

        // High-support non-collinear low-reproj sfm_support exemption
        require(!shouldDropBySfmSupport(0.50, 0.60, 10, 0.03, 0.8, true),
                "High-support non-collinear low-reproj line should be exempt from sfm_support drop");
        require(shouldDropBySfmSupport(0.50, 0.60, 10, 0.03, 2.0, true),
                "High-reproj line should NOT be exempt from sfm_support drop");
        require(shouldDropBySfmSupport(0.50, 0.60, 10, 0.03, 0.8, false),
                "Collinear line should NOT be exempt from sfm_support drop");

        // Collinear vertical facade exemption (narrow street canyon)
        require(!shouldDropCollinearLowSupport(4, 0.01, 1.0, 0.10, true, 0.05, 0.03, 0.95),
                "Vertical facade on surface should be exempt from collinear low-vis drop");
        require(shouldDropCollinearLowSupport(4, 0.01, 1.0, 0.10, true, 0.20, 0.03, 0.95),
                "Far-floating vertical line (>4*p50) should still drop");

        // 3D horizontal surface consistency check (floating +3.7m zebra vs true road vs vertical facade vs 3D-anchored roof)
        std::vector<float> roadSfm(20 * 3);
        std::vector<int> knn3(3 * 20);
        for (int i = 0; i < 20; ++i)
        {
            const float x = -15.0f + 7.5f * static_cast<float>(i % 5);
            const float y = -15.0f + 10.0f * static_cast<float>(i / 5);
            const float z = 10.0f + ((i % 2 == 0) ? 0.12f : -0.10f);
            roadSfm[i * 3 + 0] = x;
            roadSfm[i * 3 + 1] = y;
            roadSfm[i * 3 + 2] = z;
        }
        for (int s = 0; s < 3; ++s)
            for (int i = 0; i < 20; ++i)
                knn3[s * 20 + i] = i;

        const double medAlt = 800.0;
        require(shouldDropBy3DHorizontalSurface(cv::Vec3d(-5, 0, 13.7), cv::Vec3d(5, 0, 13.7), 3.7,
                roadSfm.data(), knn3.data(), 20, 0.0, medAlt),
                "Floating +3.7m horizontal zebra ghost must drop");
        require(!shouldDropBy3DHorizontalSurface(cv::Vec3d(-5, 0, 10.1), cv::Vec3d(5, 0, 10.1), 0.1,
                roadSfm.data(), knn3.data(), 20, 0.0, medAlt),
                "True road line on surface must keep");
        require(!shouldDropBy3DHorizontalSurface(cv::Vec3d(-5, 0, 10.0), cv::Vec3d(-5, 0, 40.0), 3.7,
                roadSfm.data(), knn3.data(), 20, 1.0, medAlt),
                "Vertical facade line must be exempt from 3D horizontal surface filter");
        require(!shouldDropBy3DHorizontalSurface(cv::Vec3d(-5, 0, 13.7), cv::Vec3d(5, 0, 13.7), 0.5,
                roadSfm.data(), knn3.data(), 20, 0.0, medAlt),
                "3D-anchored horizontal line (d3Min < 0.002*alt) must keep");
    }

    // 11. Recall-preserving density guard, 14/15 foreground guard, XY bounds, multi-strip sfm_support, and boundary collinear exemption
    {
        float P_tele[12] = {
            8750.0f, 0.0f, 4500.0f, 0.0f,
            0.0f, 8750.0f, 3000.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        const float du[15] = {-40,-20,  0, 20, 40,-30,-10, 10, 30,-40,-15, 15, 40,-25, 25};
        const float dv[15] = {-30,-30,-30,-30,-30,  0,  0,  0,  0, 30, 30, 30, 30, 15,-15};
        std::vector<float> pts(15 * 3);
        std::vector<int> knn(15);

        // Sparse-SfM 240px-wide neighborhood (du/dv scaled x5 -> sc > 120px): MUST NOT be marked smooth
        for (int i = 0; i < 15; ++i)
        {
            knn[i] = i;
            const float u = 4500.0f + 5.0f * du[i];
            const float v = 3000.0f + 5.0f * dv[i];
            const float z = 150.0f;
            pts[i * 3 + 0] = (u - 4500.0f) * z / 8750.0f;
            pts[i * 3 + 1] = (v - 3000.0f) * z / 8750.0f;
            pts[i * 3 + 2] = z;
        }
        const LocalDepthPlaneResult sparsePatch = computeLocalPlaneDepthRange(4500.0f, 3000.0f, 15, pts.data(), knn.data(), P_tele, 9000.0f);
        require(sparsePatch.isSmooth < 0.5f, "Sparse-SfM wide patch (sc>120px) must NOT be marked smooth");
        require(sparsePatch.minDepth <= 0.86f * 150.0f && sparsePatch.maxDepth >= 1.14f * 150.0f,
                "Sparse-SfM fallback must preserve full untrimmed [0.85*min, 1.15*max] envelope");

        // Dense patch with 13 flat ground points (z=100) + 2 foreground building roof points (z=88): MUST NOT be marked smooth
        for (int i = 0; i < 15; ++i)
        {
            const float u = 4500.0f + du[i];
            const float v = 3000.0f + dv[i];
            const float z = (i < 13) ? 100.0f : 88.0f;
            pts[i * 3 + 0] = (u - 4500.0f) * z / 8750.0f;
            pts[i * 3 + 1] = (v - 3000.0f) * z / 8750.0f;
            pts[i * 3 + 2] = z;
        }
        const LocalDepthPlaneResult fgPatch = computeLocalPlaneDepthRange(4500.0f, 3000.0f, 15, pts.data(), knn.data(), P_tele, 9000.0f);
        require(fgPatch.isSmooth < 0.5f, "13-ground + 2-building patch must NOT be marked smooth (14/15 foreground guard)");

        // Sparse survey-edge XY points (0.05% / 99.95%) must be preserved
        std::vector<double> exs(10010), eys(10010), ezs(10010);
        for (size_t i = 0; i < 10000; ++i)
        {
            exs[i] = 1000.0 * (static_cast<double>(i % 100) / 99.0);
            eys[i] = 1000.0 * (static_cast<double>(i / 100) / 99.0);
            ezs[i] = 20.0 * (static_cast<double>(i % 21) / 20.0);
        }
        for (size_t i = 10000; i < 10010; ++i)
        {
            exs[i] = 1350.0;
            eys[i] = -320.0;
            ezs[i] = 10.0;
        }
        double bx0, bx1, by0, by1, bz0, bz1;
        require(computeScaleInvariantBounds(exs, eys, ezs, bx0, bx1, by0, by1, bz0, bz1), "Edge XY bounds failed");
        require(bx1 >= 1350.0 && by0 <= -320.0, "Sparse survey-edge XY points should not be clipped");

        // Strict v4 sfm_support behavior restored (prevents periodic-roof floating outliers on dense datasets)
        require(shouldDropBySfmSupport(0.28, 0.30, 5, 0.03, 1.0, true),
                "obs=5 line above 8*p50 should drop under strict v4 sfm_support");
        require(shouldDropBySfmSupport(0.40, 0.50, 5, 0.03, 1.0, true),
                "Non-collinear obs=5 extreme flyaway (>15*p50) should drop");
        require(shouldDropBySfmSupport(0.16, 0.18, 4, 0.03, 1.0, true),
                "obs=4 line above 5*p50 should drop under strict v4 sfm_support");
        require(shouldDropBySfmSupport(0.16, 0.18, 4, 0.03, 1.0, false),
                "Collinear single-strip obs=4 ghost must drop at 6*p50");
        require(!shouldDropBySfmSupport(0.50, 0.60, 8, 0.03, 1.0, true),
                "Non-collinear obs=8 low-reproj line should remain exempt");

        // Low-overlap boundary collinear exemption (nVis <= 14)
        require(!shouldDropCollinearLowSupport(4, 0.01, 1.0, 0.15, true, 0.05, 0.03, 0.0, 10),
                "Low-nVis boundary single-strip on-surface line should be kept");
        require(shouldDropCollinearLowSupport(4, 0.01, 1.0, 0.15, true, 0.15, 0.03, 0.0, 10),
                "Low-nVis boundary far-floating outlier (>4*p50) should still drop");
        require(shouldDropCollinearLowSupport(4, 0.01, 1.0, 0.15, true, 0.05, 0.03, 0.0, 30),
                "Interior single-strip low-vis ghost (nVis=30) should still drop");

        // Adaptive 3D horizontal surface check with p50SfmDist:
        // Shanghai-like wide road (medAlt=800, p50SfmDist=4.35, XY sc~42m <= 12*4.35=52.2m, +3.7m zebra > 0.75*4.35=3.26m) must drop.
        std::vector<float> shRoad(20 * 3);
        std::vector<int> knn3(3 * 20);
        for (int i = 0; i < 20; ++i)
        {
            const float x = -30.0f + 15.0f * static_cast<float>(i % 5);
            const float y = -30.0f + 20.0f * static_cast<float>(i / 5);
            const float z = 10.0f + ((i % 2 == 0) ? 0.15f : -0.15f);
            shRoad[i * 3 + 0] = x;
            shRoad[i * 3 + 1] = y;
            shRoad[i * 3 + 2] = z;
        }
        for (int s = 0; s < 3; ++s)
            for (int i = 0; i < 20; ++i)
                knn3[s * 20 + i] = i;
        require(shouldDropBy3DHorizontalSurface(cv::Vec3d(-5, 0, 13.7), cv::Vec3d(5, 0, 13.7), 3.7,
                shRoad.data(), knn3.data(), 20, 0.0, 800.0, 4.35),
                "Shanghai-like wide-road +3.7m zebra ghost must drop with adaptive p50SfmDist");

        // PortCity-like low curb (medAlt=150, p50SfmDist=1.0, +0.55m curb < 0.75*1.0=0.75m) must keep.
        std::vector<float> pcRoad(20 * 3);
        for (int i = 0; i < 20; ++i)
        {
            const float x = -3.0f + 1.5f * static_cast<float>(i % 5);
            const float y = -3.0f + 2.0f * static_cast<float>(i / 5);
            const float z = 10.0f + ((i % 2 == 0) ? 0.04f : -0.04f);
            pcRoad[i * 3 + 0] = x;
            pcRoad[i * 3 + 1] = y;
            pcRoad[i * 3 + 2] = z;
        }
        require(!shouldDropBy3DHorizontalSurface(cv::Vec3d(-1, 0, 10.45), cv::Vec3d(1, 0, 10.45), 0.45,
                pcRoad.data(), knn3.data(), 20, 0.0, 150.0, 1.0),
                "PortCity-like +0.45m curb must keep with adaptive p50SfmDist=1.0");
    }

    // 12. planeSupportTier and unified v10 2-plane interior gating
    {
        const double minThirdSin = std::sin(2.0 * 3.141592653589793 / 180.0);
        const cv::Vec3d P1(-1.0, 0.0, 0.0);
        const cv::Vec3d P2(1.0, 0.0, 0.0);
        // Line along X-axis: projection plane normal rotates in YZ plane around X.
        const cv::Vec3d C0(0.0, 0.0, 10.0);   // nadir plane (0 deg)
        const cv::Vec3d C1(0.0, 2.0, 10.0);   // ~11.3 deg tilted plane
        const std::vector<cv::Vec3d> sup3 = {cv::Vec3d(0.0, -2.0, 10.0)}; // 3rd independent plane (-11.3 deg)
        require(planeSupportTier(P1, P2, C0, C1, sup3, minThirdSin) == 2,
                "3 independent planes should return tier 2");

        // Two-strip parallel cams: 4 cams defining only 2 planes separated by ~11.3 deg (> 7 deg).
        const std::vector<cv::Vec3d> sup2 = {cv::Vec3d(1.0, 0.0, 10.0), cv::Vec3d(1.0, 2.0, 10.0)};
        double maxSin = 0.0;
        require(planeSupportTier(P1, P2, C0, C1, sup2, minThirdSin, 0.121869, &maxSin) == 1 && maxSin > 0.18,
                "2 well-separated planes with 4 cameras should return tier 1");

        // Coplanar single-strip cams must return tier 0.
        const cv::Vec3d C1_col(1.0, 0.0, 10.0);
        const std::vector<cv::Vec3d> sup0 = {cv::Vec3d(2.0, 0.0, 10.0), cv::Vec3d(3.0, 0.0, 10.0)};
        require(planeSupportTier(P1, P2, C0, C1_col, sup0, minThirdSin) == 0,
                "Coplanar cameras should return tier 0");

        // shouldRejectTwoPlaneInterior: pure near-nadir & low-overlap edges allowed; multi-angle interiors blocked.
        require(!shouldRejectTwoPlaneInterior(1, true, 40, 40),
                "Tier 1 on pure near-nadir scene (e.g. 03 outer edges) must be allowed");
        require(!shouldRejectTwoPlaneInterior(1, false, 12, 24),
                "Tier 1 on low-overlap boundary (nVis<=18 && nVisAll<=35) must be allowed");
        require(shouldRejectTwoPlaneInterior(1, false, 20, 25),
                "Tier 1 on high-overlap interior (nVis>18) must be rejected");
        require(shouldRejectTwoPlaneInterior(1, false, 10, 45),
                "Tier 1 on 5-lens multi-angle interior (nVisAll>35) must be rejected");
        require(!shouldRejectTwoPlaneInterior(2, false, 50, 120),
                "Tier 2 (>=3 planes) must never be rejected by 2-plane interior gate");
    }

    std::cout << "PASS: GeomFilter bounds, collinearity, reprojection, maxMinPt, SfM support, roof-antialias, focal-adaptive, facade-aware, recall-preserve, adaptive-edge, and plane-tier checks\n";
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << "FAIL: " << e.what() << std::endl;
    return 1;
}
