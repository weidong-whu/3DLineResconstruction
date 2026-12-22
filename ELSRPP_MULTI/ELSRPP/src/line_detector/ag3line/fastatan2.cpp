#include "line_detector/ag3line/fastatan2.h"
#include <cmath>
#define M_PI 3.1415926535
#define M_PI_2 1.570796
#define M_PI_4 0.78539816
#define M_PI_4_P_0273	1.05839816339744830962 //M_PI/4 + 0.273

double atan2approx(double y, double x)
{
	double absx, absy;
	absy = fabs(y);
	absx = fabs(x);
	short octant = ((x < 0) << 2) + ((y < 0) << 1) + (absx <= absy);
	switch (octant) {
	case 0: {
		if (x == 0 && y == 0)
			return 0;
		double val = absy / absx;
		return (M_PI_4_P_0273 - 0.273 * val) * val; //1st octant
		break;
	}
	case 1: {
		if (x == 0 && y == 0)
			return 0.0;
		double val = absx / absy;
		return M_PI_2 - (M_PI_4_P_0273 - 0.273 * val) * val; //2nd octant
		break;
	}
	case 2: {
		double val = absy / absx;
		return -(M_PI_4_P_0273 - 0.273 * val) * val; //8th octant
		break;
	}
	case 3: {
		double val = absx / absy;
		return -M_PI_2 + (M_PI_4_P_0273 - 0.273 * val) * val;//7th octant
		break;
	}
	case 4: {
		double val = absy / absx;
		return  M_PI - (M_PI_4_P_0273 - 0.273 * val) * val;  //4th octant
	}
	case 5: {
		double val = absx / absy;
		return  M_PI_2 + (M_PI_4_P_0273 - 0.273 * val) * val;//3rd octant
		break;
	}
	case 6: {
		double val = absy / absx;
		return -M_PI + (M_PI_4_P_0273 - 0.273 * val) * val; //5th octant
		break;
	}
	case 7: {
		double val = absx / absy;
		return -M_PI_2 - (M_PI_4_P_0273 - 0.273 * val) * val; //6th octant
		break;
	}
	default:
		return 0.0;
	}
}