#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

// Clip in double precision BEFORE conversion to int or pixel enumeration.
// Projected endpoints may approach infinity near a camera's focal plane.
inline bool clipSearchSegment(double x1, double y1, double x2, double y2,
                              int width, int height, int margin,
                              int& ax, int& ay, int& bx, int& by)
{
    if (width <= 0 || height <= 0 || margin < 0 ||
        !std::isfinite(x1) || !std::isfinite(y1) ||
        !std::isfinite(x2) || !std::isfinite(y2))
        return false;
    const double dx = x2 - x1, dy = y2 - y1;
    if (!std::isfinite(dx) || !std::isfinite(dy)) return false;
    const double left = -double(margin), top = -double(margin);
    const double right = double(width - 1) + margin;
    const double bottom = double(height - 1) + margin;
    const double p[] = {-dx, dx, -dy, dy};
    const double q[] = {x1-left, right-x1, y1-top, bottom-y1};
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 4; ++i)
    {
        if (p[i] == 0.0) { if (q[i] < 0.0) return false; continue; }
        const double r = q[i] / p[i];
        if (p[i] < 0.0) lo = std::max(lo, r);
        else hi = std::min(hi, r);
        if (lo > hi) return false;
    }
    ax = static_cast<int>(std::lround(std::clamp(x1+lo*dx, left, right)));
    ay = static_cast<int>(std::lround(std::clamp(y1+lo*dy, top, bottom)));
    bx = static_cast<int>(std::lround(std::clamp(x1+hi*dx, left, right)));
    by = static_cast<int>(std::lround(std::clamp(y1+hi*dy, top, bottom)));
    return true;
}

inline void boundedSearchPixels(double x1, double y1, double x2, double y2,
                                int width, int height, int margin,
                                std::vector<int>& xx, std::vector<int>& yy)
{
    xx.clear(); yy.clear();
    int ax, ay, bx, by;
    if (!clipSearchSegment(x1,y1,x2,y2,width,height,margin,ax,ay,bx,by)) return;
    const int dx = std::abs(bx-ax), dy = std::abs(by-ay);
    xx.reserve(std::max(dx,dy)+1); yy.reserve(std::max(dx,dy)+1);
    const int ix = (bx>ax)-(bx<ax), iy = (by>ay)-(by<ay);
    int error = dx >= dy ? 2*dy-dx : 2*dx-dy;
    xx.push_back(ax); yy.push_back(ay);
    while (ax!=bx || ay!=by)
    {
        if (dx>=dy)
        {
            if (error>0 || (error==0 && ix>0)) {error-=2*dx; ay+=iy;}
            error+=2*dy; ax+=ix;
        }
        else
        {
            if (error>0 || (error==0 && iy>0)) {error-=2*dy; ax+=ix;}
            error+=2*dx; ay+=iy;
        }
        xx.push_back(ax); yy.push_back(ay);
    }
}
