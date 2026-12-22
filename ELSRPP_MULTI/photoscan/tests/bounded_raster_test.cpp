#include "BoundedRaster.h"
#include "BasicMath.h"
#include <iostream>
#include <limits>
#include <stdexcept>

static void check(bool condition) { if (!condition) throw std::runtime_error("bounded raster check failed"); }

int main()
{
    std::vector<int> x,y,oldx,oldy;
    for (int ax=1; ax<30; ax+=4) for (int ay=1; ay<30; ay+=4)
        for (int bx=1; bx<30; bx+=4) for (int by=1; by<30; by+=4)
        {
            Bresenham(ax,ay,bx,by,oldx,oldy);
            boundedSearchPixels(ax,ay,bx,by,40,40,0,x,y);
            check(x==oldx && y==oldy);
        }
    // Previously this would attempt to create four billion integer entries.
    boundedSearchPixels(-1e9,50,1e9,50,8000,6000,3,x,y);
    check(x.size()==8006 && x.front()==-3 && x.back()==8002);
    check(y.front()==50 && y.back()==50);
    boundedSearchPixels(-1e9,-1e9,-1e8,-1e8,8000,6000,0,x,y);
    check(x.empty() && y.empty());
    boundedSearchPixels(std::numeric_limits<double>::infinity(),0,20,20,8000,6000,0,x,y);
    check(x.empty() && y.empty());
    boundedSearchPixels(std::numeric_limits<double>::quiet_NaN(),0,20,20,8000,6000,0,x,y);
    check(x.empty() && y.empty());
    boundedSearchPixels(10,-1e9,10,1e9,8000,6000,0,x,y);
    check(x.size()==6000 && y.front()==0 && y.back()==5999);
    std::cout << "PASS: interior equivalence, billion-pixel clipping, offscreen and nonfinite projections\n";
}
