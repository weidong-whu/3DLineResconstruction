#include "math.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

#include "BasicMath.h"

#include "SingleImage.h"
struct LP
{
    int i, j;
    float cx, cy, x1, y1, x2, y2;
};

void pt2FarestEnd(float x, float y, float *lines, int i, int size, float &nx, float &ny)
{
    float x1, y1, x2, y2;

    int ind = i * 7;
    x1 = lines[ind];
    y1 = lines[ind + 1];

    x2 = lines[ind + 2];
    y2 = lines[ind + 3];

    if (norm_no_sqrt(x1 - x, y1 - y) > norm_no_sqrt(x2 - x, y2 - y))
    {
        nx = x1;
        ny = y1;
    }
    else
    {
        nx = x2;
        ny = y2;
    }
}

void pt2NearestEnd(float x, float y, float *lines, int i, int size, float &nx, float &ny)
{
    float x1, y1, x2, y2;

    int ind;
    ind = 7 * i;
    x1 = lines[ind];
    y1 = lines[ind + 1];

    x2 = lines[ind + 2];
    y2 = lines[ind + 3];

    if (norm_no_sqrt(x1 - x, y1 - y) < norm_no_sqrt(x2 - x, y2 - y))
    {
        nx = x1;
        ny = y1;
    }
    else
    {
        nx = x2;
        ny = y2;
    }
}

bool LineLineIntersect(float x1, float y1,         // Line 1 start
                       float x2, float y2,         // Line 1 end
                       float x3, float y3,         // Line 2 start
                       float x4, float y4,         // Line 2 end
                       float &ixOut, float &iyOut) // Output
{
    // http://mathworld.wolfram.com/Line-LineIntersection.html

    float x1mx2 = x1 - x2;
    float x3mx4 = x3 - x4;
    float y1my2 = y1 - y2;
    float y3my4 = y3 - y4;

    float denom = det(x1mx2, y1my2, x3mx4, y3my4);
    if (denom == 0.0) // Lines don't seem to cross
    {
        ixOut = 0;
        iyOut = 0;
        return false;
    }

    float detL1 = det(x1, y1, x2, y2);
    float detL2 = det(x3, y3, x4, y4);
    float xnom = det(detL1, x1mx2, detL2, x3mx4);
    float ynom = det(detL1, y1my2, detL2, y3my4);

    ixOut = xnom / denom;
    iyOut = ynom / denom;
    return true; // All OK
}

bool pt2LineDis(float x, float y, float *lines, int index, float dist_2)
{

    int ind = index * 7;

    if (norm_no_sqrt(lines[ind] - x, lines[ind + 1] - y) <= dist_2)
        return true;

    if (norm_no_sqrt(lines[ind + 2] - x, lines[ind + 3] - y) <= dist_2)
        return true;

    return false;
}

int boolPtinLine(float x, float y, float *lines, int i, int j, int size)
{
    // the i-th line
    float ax, ay, bx, by;

    int ind = 7 * i;
    ax = lines[ind] - x;
    ay = lines[ind + 1] - y;
    bx = lines[ind + 2] - x;
    by = lines[ind + 3] - y;

    if (ax * bx + ay * by < 0)
        return i;

    // the j-th line
    ind = 7 * j;
    ax = lines[ind] - x;
    ay = lines[ind + 1] - y;
    bx = lines[ind + 2] - x;
    by = lines[ind + 3] - y;

    if (ax * bx + ay * by < 0)
        return j;

    return -1;
}

void crossPT(float *lines, int size, float costhre, float dist, std::vector<LP> &lps)
{
    if (size < 2)
        return;

    int k;
    LP lp;

    float cost, cx, cy;
    const float dist_2 = dist * dist;
    const float pad = std::max(dist, 0.0f) + 1.0f;
    float x3, y3, vx3, vy3;

    struct LineMeta
    {
        float vx, vy, norm;
        float minx, maxx, miny, maxy;
    };
    std::vector<LineMeta> meta(size);
    float gminx = std::numeric_limits<float>::max();
    float gminy = std::numeric_limits<float>::max();
    float gmaxx = -std::numeric_limits<float>::max();
    float gmaxy = -std::numeric_limits<float>::max();
    for (int i = 0; i < size; ++i)
    {
        const int ptr = i * 7;
        const float x1 = lines[ptr], y1 = lines[ptr + 1], x2 = lines[ptr + 2], y2 = lines[ptr + 3];
        LineMeta &m = meta[i];
        m.vx = x1 - x2;
        m.vy = y1 - y2;
        m.norm = normM(m.vx, m.vy);
        m.minx = std::min(x1, x2) - pad;
        m.maxx = std::max(x1, x2) + pad;
        m.miny = std::min(y1, y2) - pad;
        m.maxy = std::max(y1, y2) + pad;
        gminx = std::min(gminx, m.minx);
        gminy = std::min(gminy, m.miny);
        gmaxx = std::max(gmaxx, m.maxx);
        gmaxy = std::max(gmaxy, m.maxy);
    }

    const float spanX = std::max(1.0f, gmaxx - gminx);
    const float spanY = std::max(1.0f, gmaxy - gminy);
    const float cellSize = std::max({pad * 2.0f, 32.0f, spanX / 256.0f, spanY / 256.0f});
    const int gridW = std::max(1, static_cast<int>(std::ceil(spanX / cellSize)) + 1);
    const int gridH = std::max(1, static_cast<int>(std::ceil(spanY / cellSize)) + 1);
    const float invCell = 1.0f / cellSize;

    std::vector<std::vector<int>> grid(static_cast<std::size_t>(gridW) * static_cast<std::size_t>(gridH));
    for (int i = 0; i < size; ++i)
    {
        const LineMeta &m = meta[i];
        const int gx0 = std::clamp(static_cast<int>((m.minx - gminx) * invCell), 0, gridW - 1);
        const int gx1 = std::clamp(static_cast<int>((m.maxx - gminx) * invCell), 0, gridW - 1);
        const int gy0 = std::clamp(static_cast<int>((m.miny - gminy) * invCell), 0, gridH - 1);
        const int gy1 = std::clamp(static_cast<int>((m.maxy - gminy) * invCell), 0, gridH - 1);
        for (int gy = gy0; gy <= gy1; ++gy)
        {
            const int rowOff = gy * gridW;
            for (int gx = gx0; gx <= gx1; ++gx)
                grid[rowOff + gx].push_back(i);
        }
    }

    std::vector<int> seen(size, 0);
    int stamp = 0;
    std::vector<int> candidates;

    for (int i = 0; i < size; i++)
    {
        const int ptri = i * 7;
        const LineMeta &mi = meta[i];
        ++stamp;
        candidates.clear();

        const int gx0 = std::clamp(static_cast<int>((mi.minx - gminx) * invCell), 0, gridW - 1);
        const int gx1 = std::clamp(static_cast<int>((mi.maxx - gminx) * invCell), 0, gridW - 1);
        const int gy0 = std::clamp(static_cast<int>((mi.miny - gminy) * invCell), 0, gridH - 1);
        const int gy1 = std::clamp(static_cast<int>((mi.maxy - gminy) * invCell), 0, gridH - 1);
        for (int gy = gy0; gy <= gy1; ++gy)
        {
            const int rowOff = gy * gridW;
            for (int gx = gx0; gx <= gx1; ++gx)
            {
                for (int j : grid[rowOff + gx])
                {
                    if (j <= i || seen[j] == stamp)
                        continue;
                    seen[j] = stamp;
                    const LineMeta &mj = meta[j];
                    if (mi.maxx < mj.minx || mj.maxx < mi.minx || mi.maxy < mj.miny || mj.maxy < mi.miny)
                        continue;
                    candidates.push_back(j);
                }
            }
        }
        std::sort(candidates.begin(), candidates.end());

        for (int j : candidates)
        {
            const int ptrj = j * 7;
            const LineMeta &mj = meta[j];

            cost = dot(mi.vx, mi.vy, mj.vx, mj.vy) / (mi.norm * mj.norm);

            if (abs(cost) >= costhre)
                continue;

            // check if there exist line intersection
            if (!LineLineIntersect(lines[ptri], lines[ptri + 1],     // Line 1 start
                                   lines[ptri + 2], lines[ptri + 3], // Line 1 end
                                   lines[ptrj], lines[ptrj + 1],     // Line 1 start
                                   lines[ptrj + 2], lines[ptrj + 3], // Line 2 end
                                   cx, cy))
                continue;

            // check if the intersection is in one line segment
            k = boolPtinLine(cx, cy, lines, i, j, size);
            if (k >= 0)
            {
                // take the endpoint of k-th line
                lp.i = i;
                lp.j = j;
                lp.cx = cx;
                lp.cy = cy;

                // calculate v3;
                if (k == i)
                    k = j;
                else
                    k = i;

                pt2NearestEnd(cx, cy, lines, k, size, x3, y3);
                vx3 = x3 - cx;
                vy3 = y3 - cy;

                if (normM(vx3, vy3) >= dist)
                    continue;

                pt2FarestEnd(cx, cy, lines, k, size, x3, y3);
                lp.x1 = x3;
                lp.y1 = y3;

                if (k == i)
                    k = j;
                else
                    k = i;

                pt2FarestEnd(cx, cy, lines, k, size, x3, y3);
                lp.x2 = x3;
                lp.y2 = y3;

                lps.push_back(lp);
                continue;
            }

            // check the distance to endpoints
            if (!(pt2LineDis(cx, cy, lines, i, dist_2) && pt2LineDis(cx, cy, lines, j, dist_2)))
                continue;
            // then add it

            lp.i = i;
            lp.j = j;
            lp.cx = cx;
            lp.cy = cy;

            pt2FarestEnd(cx, cy, lines, i, size, x3, y3);
            lp.x1 = x3;
            lp.y1 = y3;
            pt2FarestEnd(cx, cy, lines, j, size, x3, y3);
            lp.x2 = x3;
            lp.y2 = y3;
            lps.push_back(lp);
        }
    }
}

void callCrossPt(cv::Mat *lp_Mf, float *lines, int size, float costhre, float dist)
{

    std::vector<LP> lps;
    crossPT(lines, size, costhre, dist, lps);

    int lpsize = lps.size();

    *lp_Mf = cv::Mat(lpsize, 8, CV_32FC1);
    float *outlp = (float *)lp_Mf->data;

    float a[2], b[2], vec1[2], vec2[2];

    int id1, id2;
    float *l1, *l2;

    int ind = 0;

    for (int i = 0; i < lpsize; i++)
    {
        ind = i * 8;
        outlp[ind + 0] = lps.at(i).i;
        outlp[ind + 1] = lps.at(i).j;
        outlp[ind + 2] = lps.at(i).cx;
        outlp[ind + 3] = lps.at(i).cy;

        a[0] = lps.at(i).x1 - lps.at(i).cx;
        a[1] = lps.at(i).y1 - lps.at(i).cy;

        b[0] = lps.at(i).x2 - lps.at(i).cx;
        b[1] = lps.at(i).y2 - lps.at(i).cy;

        outlp[ind + 4] = std::acos(std::clamp(cos_vec(a, b), -1.0f, 1.0f));

        id1 = lps.at(i).i;
        id2 = lps.at(i).j;

        l1 = lines + id1 * 7;
        l2 = lines + id2 * 7;

        vec1[0] = l1[2] - l1[0];
        vec1[1] = l1[3] - l1[1];

        vec2[0] = l2[2] - l2[0];
        vec2[1] = l2[3] - l2[1];

        outlp[ind + 5] = ang_of_vec(vec1[0], vec1[1], vec2[0], vec2[1]);

        if (vec1[0] * a[0] + vec1[1] * a[1] > 0)
            outlp[ind + 6] = 1;
        else
            outlp[ind + 6] = 0;

        if (vec2[0] * b[0] + vec2[1] * b[1] > 0)
            outlp[ind + 7] = 1;
        else
            outlp[ind + 7] = 0;
    }
}

void parallel_2lines(float *lines, int size, float costhre, float distmin, float distmax, cv::Mat &ppl_)
{
    if (size < 2)
    {
        ppl_.release();
        return;
    }

    float veca[2], linef[3], mid[2], intervec[2], intervec_mid[2], nearestPt[2];
    float d1, d2;
    const float pad = std::max(distmax, 0.0f) * 1.05f + 2.0f;

    struct LineMeta
    {
        float vx, vy, norm, midx, midy;
        float minx, maxx, miny, maxy;
    };
    std::vector<LineMeta> meta(size);
    float gminx = std::numeric_limits<float>::max();
    float gminy = std::numeric_limits<float>::max();
    float gmaxx = -std::numeric_limits<float>::max();
    float gmaxy = -std::numeric_limits<float>::max();
    for (int i = 0; i < size; ++i)
    {
        const int ptr = i * 7;
        const float x1 = lines[ptr], y1 = lines[ptr + 1], x2 = lines[ptr + 2], y2 = lines[ptr + 3];
        LineMeta &m = meta[i];
        m.vx = x1 - x2;
        m.vy = y1 - y2;
        m.norm = normM(m.vx, m.vy);
        m.midx = (x1 + x2) * 0.5f;
        m.midy = (y1 + y2) * 0.5f;
        m.minx = std::min(x1, x2) - pad;
        m.maxx = std::max(x1, x2) + pad;
        m.miny = std::min(y1, y2) - pad;
        m.maxy = std::max(y1, y2) + pad;
        gminx = std::min(gminx, m.minx);
        gminy = std::min(gminy, m.miny);
        gmaxx = std::max(gmaxx, m.maxx);
        gmaxy = std::max(gmaxy, m.maxy);
    }

    const float spanX = std::max(1.0f, gmaxx - gminx);
    const float spanY = std::max(1.0f, gmaxy - gminy);
    const float cellSize = std::max({pad * 2.0f, 32.0f, spanX / 256.0f, spanY / 256.0f});
    const int gridW = std::max(1, static_cast<int>(std::ceil(spanX / cellSize)) + 1);
    const int gridH = std::max(1, static_cast<int>(std::ceil(spanY / cellSize)) + 1);
    const float invCell = 1.0f / cellSize;

    std::vector<std::vector<int>> grid(static_cast<std::size_t>(gridW) * static_cast<std::size_t>(gridH));
    for (int j = 0; j < size; ++j)
    {
        const LineMeta &m = meta[j];
        const int gx0 = std::clamp(static_cast<int>((m.minx - gminx) * invCell), 0, gridW - 1);
        const int gx1 = std::clamp(static_cast<int>((m.maxx - gminx) * invCell), 0, gridW - 1);
        const int gy0 = std::clamp(static_cast<int>((m.miny - gminy) * invCell), 0, gridH - 1);
        const int gy1 = std::clamp(static_cast<int>((m.maxy - gminy) * invCell), 0, gridH - 1);
        for (int gy = gy0; gy <= gy1; ++gy)
        {
            const int rowOff = gy * gridW;
            for (int gx = gx0; gx <= gx1; ++gx)
                grid[rowOff + gx].push_back(j);
        }
    }

    std::vector<cv::Vec<float, 6>> outRows;
    for (int i = 0; i < size; i++)
    {
        int ptri = i * 7;
        const LineMeta &mi = meta[i];

        veca[0] = mi.vx;
        veca[1] = mi.vy;
        mid[0] = mi.midx;
        mid[1] = mi.midy;

        cross_v2(lines + ptri, linef);

        const int gx = std::clamp(static_cast<int>((mid[0] - gminx) * invCell), 0, gridW - 1);
        const int gy = std::clamp(static_cast<int>((mid[1] - gminy) * invCell), 0, gridH - 1);
        const auto &bucket = grid[gy * gridW + gx];

        for (int j : bucket)
        {
            if (j <= i)
                continue;
            const LineMeta &mj = meta[j];
            if (mid[0] < mj.minx || mid[0] > mj.maxx || mid[1] < mj.miny || mid[1] > mj.maxy)
                continue;

            int ptrj = j * 7;
            float cost = dot(mi.vx, mi.vy, mj.vx, mj.vy) / (mi.norm * mj.norm);

            if (abs(cost) <= costhre)
                continue;

            // distance
            d1 = point_2_line_dis(lines + ptrj, linef);
            if (d1 < distmin || d1 > distmax)
                continue;

            d2 = point_2_line_dis(lines + ptrj + 2, linef);
            if (d2 < distmin || d2 > distmax)
                continue;

            // intersection
            intervec[0] = lines[ptrj] - lines[ptrj + 2];
            intervec[1] = lines[ptrj + 1] - lines[ptrj + 3];
            intervec_mid[0] = mid[0] - lines[ptrj + 2];
            intervec_mid[1] = mid[1] - lines[ptrj + 3];

            if (intervec[0] * intervec_mid[0] + intervec[1] * intervec_mid[1] < 0)
                continue;

            intervec[0] = lines[ptrj + 2] - lines[ptrj];
            intervec[1] = lines[ptrj + 3] - lines[ptrj + 1];
            intervec_mid[0] = mid[0] - lines[ptrj];
            intervec_mid[1] = mid[1] - lines[ptrj + 1];

            if (intervec[0] * intervec_mid[0] + intervec[1] * intervec_mid[1] < 0)
                continue;

            cv::Vec<float, 6> row;
            if (dot_v2(veca[0], veca[1], mj.vx, mj.vy) < 0)
            {
                row[0] = static_cast<float>(i);
                row[1] = static_cast<float>(j);
            }
            else
            {
                row[0] = static_cast<float>(j);
                row[1] = static_cast<float>(i);
            }

            float unitVecA[2] = {veca[0], veca[1]};
            closestPointAlongLine(lines + ptri, unitVecA, lines + ptrj, nearestPt);
            row[2] = (lines[ptrj] + nearestPt[0]) / 2;
            row[3] = (lines[ptrj + 1] + nearestPt[1]) / 2;

            unitVecA[0] = veca[0];
            unitVecA[1] = veca[1];
            closestPointAlongLine(lines + ptri, unitVecA, lines + ptrj + 2, nearestPt);
            row[4] = (lines[ptrj + 2] + nearestPt[0]) / 2;
            row[5] = (lines[ptrj + 3] + nearestPt[1]) / 2;

            outRows.push_back(row);
        }
    }
    if (outRows.empty())
    {
        ppl_.release();
    }
    else
    {
        ppl_ = cv::Mat(static_cast<int>(outRows.size()), 6, CV_32FC1, outRows.data()).clone();
    }
}
