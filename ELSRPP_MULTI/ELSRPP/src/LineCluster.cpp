//
//  LineCluster.cpp
//
//  Created by Alexxxxx on 2024/7/14.
//
#include "LineCluster.h"
#include "LineExport.h"
#include "BasicMath.h"
#include "GeomFilter.h"
#include"Parameters.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <iomanip>
#include <mutex>

cv::Vec3d crossProduct(const cv::Vec3d& v1, const cv::Vec3d& v2) {
	return v1.cross(v2);
}

double getDist(const cv::Vec3d& point1, const cv::Vec3d& point2) {
	return cv::norm(point1 - point2);
}

void LineEquation(const cv::Vec3d& V1, const cv::Vec3d& V2, cv::Vec3d& abc) {
	double x1 = V1[0], y1 = V1[1], z1 = V1[2];
	double x2 = V2[0], y2 = V2[1], z2 = V2[2];

	if (x1 == x2 && y1 == y2 && z1 == z2) {
		abc = cv::Vec3d(0, 0, 0);
	}
	else {
		double denom = sqrt(pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2));
		abc = cv::Vec3d((x2 - x1) / denom, (y2 - y1) / denom, (z2 - z1) / denom);
	}
}


void line2lineDist(const cv::Mat& l3d, const cv::Mat& cen, const cv::Mat& cen2, cv::Vec3d& O1, cv::Vec3d& O2, double& dist) {
	
	cv::Vec3d P1 = l3d.row(0).colRange(0, 3);
	cv::Vec3d P2 = l3d.row(0).colRange(3, 6);
	cv::Vec3d Q1 = cen.row(0);
	cv::Vec3d Q2 = cen2.row(0);

	cv::Vec3d abc1, abc2;
	LineEquation(P1, P2, abc1);
	LineEquation(Q1, Q2, abc2);

	cv::Vec3d v1 = P2 - P1;
	cv::Vec3d v2 = Q2 - Q1;

	cv::Vec3d n1 = crossProduct(crossProduct(v1, v2), v1);
	double A1 = n1[0], B1 = n1[1], C1 = n1[2];
	double D1 = -A1 * P1[0] - B1 * P1[1] - C1 * P1[2];

	cv::Vec3d n2 = crossProduct(crossProduct(v1, v2), v2);
	double A2 = n2[0], B2 = n2[1], C2 = n2[2];
	double D2 = -A2 * Q1[0] - B2 * Q1[1] - C2 * Q1[2];

	double t1 = -(A2 * P1[0] + B2 * P1[1] + C2 * P1[2] + D2) / (A2 * abc1[0] + B2 * abc1[1] + C2 * abc1[2]);
	O1 = P1 + t1 * abc1;

	double t2 = -(A1 * Q1[0] + B1 * Q1[1] + C1 * Q1[2] + D1) / (A1 * abc2[0] + B1 * abc2[1] + C1 * abc2[2]);
	O2 = Q1 + t2 * abc2;

	dist = getDist(O1, O2);
}

double calculateAngle(const cv::Vec3d& vec1, const cv::Vec3d& vec2) {
	double dotProduct = vec1.dot(vec2);

	double normVec1 = cv::norm(vec1);
	double normVec2 = cv::norm(vec2);
	if (normVec1 <= 0.0 || normVec2 <= 0.0) {
		return std::numeric_limits<double>::quiet_NaN();
	}

	double cosAngle = std::clamp(dotProduct / (normVec1 * normVec2), -1.0, 1.0);

	double angle = std::acos(cosAngle);

	return angle;
}

cv::Mat pt2LineDis(cv::Mat P, cv::Mat A, cv::Mat B) {
	cv::Mat AB = B - A;
	cv::Mat AP = P - A;

	double dotAPAB = AP.dot(AB);
	double dotABAB = AB.dot(AB);

	cv::Mat projP = A + (dotAPAB / dotABAB) * AB;
	cv::Mat err3 = projP - P;

	return err3;
}

double mvncdf(const Eigen::VectorXd& x, const Eigen::VectorXd& mean, const Eigen::MatrixXd& cov) {
	Eigen::LLT<Eigen::MatrixXd> llt(cov);
	Eigen::MatrixXd L = llt.matrixL();

	Eigen::VectorXd z = L.triangularView<Eigen::Lower>().solve(x - mean);

	boost::math::normal_distribution<> standard_normal(0, 1);
	double p = 1.0;
	for (int i = 0; i < z.size(); ++i) {
		p *= boost::math::cdf(standard_normal, z(i));
	}

	return p;
}

void triangulate(cv::Mat left_cam, cv::Mat right_cam, cv::Mat left_pts, cv::Mat right_pts, cv::Mat& space_pts) {
	cv::Mat re_space_pts;
	cv::triangulatePoints(left_cam, right_cam, left_pts.t(), right_pts.t(), re_space_pts);
	space_pts = cv::Mat(left_pts.rows, 3, CV_32FC1);

	space_pts.col(0) = (re_space_pts.row(0) / re_space_pts.row(3)).t();
	space_pts.col(1) = (re_space_pts.row(1) / re_space_pts.row(3)).t();
	space_pts.col(2) = (re_space_pts.row(2) / re_space_pts.row(3)).t();
}

void getMeanStd(double mean, double stdv, double n, double new_d, double& new_mean, double& new_std) {
	new_mean = (n * mean + new_d) / (n + 1.0);
	new_std = std::sqrt(((n - 1.0) * stdv * stdv + n * mean * mean + new_d * new_d - (n + 1.0) * new_mean * new_mean) / n);
}

double median(std::vector<double>& vec) {
	std::sort(vec.begin(), vec.end());
	size_t size = vec.size();
	if (size % 2 == 0) {
		return (vec[size / 2 - 1] + vec[size / 2]) / 2.0;
	}
	else {
		return vec[size / 2];
	}
}

double medianStds(const cv::Mat& stdArr) {
	cv::Mat stdA = stdArr.reshape(1, stdArr.rows * stdArr.cols);

	std::vector<cv::Vec3f> vecA;
	for (int i = 0; i < stdA.rows; ++i) {
		cv::Vec3f row(stdA.at<float>(i, 0), stdA.at<float>(i, 1), stdA.at<float>(i, 2));
		if (row[0] != 0 && row[1] != 0 && row[2] != 0) {
			vecA.push_back(row);
		}
	}

	if (vecA.empty()) {
		return 0;
	}

	std::vector<double> col1, col2, col3;
	for (const auto& row : vecA) {
		col1.push_back(row[0]);
		col2.push_back(row[1]);
		col3.push_back(row[2]);
	}

	double stx = median(col1);
	double sty = median(col2);
	double stz = median(col3);

	double distmean = std::sqrt(std::pow(2 * stx, 2) + std::pow(2 * sty, 2) + std::pow(2 * stz, 2));

	return distmean;
}

namespace {
inline cv::Vec3f triangulatePointFast(const cv::Matx34d& P1, const cv::Matx34d& P2, float x1, float y1, float x2, float y2) {
	Eigen::Matrix4d A;
	for (int c = 0; c < 4; ++c) {
		A(0, c) = static_cast<double>(x1) * P1(2, c) - P1(0, c);
		A(1, c) = static_cast<double>(y1) * P1(2, c) - P1(1, c);
		A(2, c) = static_cast<double>(x2) * P2(2, c) - P2(0, c);
		A(3, c) = static_cast<double>(y2) * P2(2, c) - P2(1, c);
	}
	Eigen::JacobiSVD<Eigen::Matrix4d> svd(A, Eigen::ComputeFullV);
	Eigen::Vector4d X = svd.matrixV().col(3);
	const double w = X(3);
	if (std::abs(w) < 1e-15) {
		return cv::Vec3f(0.0f, 0.0f, 0.0f);
	}
	return cv::Vec3f(static_cast<float>(X(0) / w), static_cast<float>(X(1) / w), static_cast<float>(X(2) / w));
}

inline cv::Vec3f pt2LineDisVec3f(const cv::Vec3f& P, const cv::Vec3f& A, const cv::Vec3f& B) {
	const cv::Vec3f AB = B - A;
	const cv::Vec3f AP = P - A;
	const double dotAPAB = static_cast<double>(AP[0]) * AB[0] + static_cast<double>(AP[1]) * AB[1] + static_cast<double>(AP[2]) * AB[2];
	const double dotABAB = static_cast<double>(AB[0]) * AB[0] + static_cast<double>(AB[1]) * AB[1] + static_cast<double>(AB[2]) * AB[2];
	const float s = static_cast<float>(dotAPAB / dotABAB);
	const cv::Vec3f projP = A + s * AB;
	return projP - P;
}

inline cv::Vec3d pt2LineDisVec3d(const cv::Vec3d& P, const cv::Vec3d& A, const cv::Vec3d& B) {
	const cv::Vec3d AB = B - A;
	const cv::Vec3d AP = P - A;
	const double dotAPAB = AP.dot(AB);
	const double dotABAB = AB.dot(AB);
	const cv::Vec3d projP = A + (dotAPAB / dotABAB) * AB;
	return projP - P;
}

inline void line2lineDistFast(const cv::Vec3d& P1, const cv::Vec3d& P2, const cv::Vec3d& Q1, const cv::Vec3d& Q2, cv::Vec3d& O1, cv::Vec3d& O2, double& dist) {
	cv::Vec3d abc1, abc2;
	LineEquation(P1, P2, abc1);
	LineEquation(Q1, Q2, abc2);

	const cv::Vec3d v1 = P2 - P1;
	const cv::Vec3d v2 = Q2 - Q1;
	const cv::Vec3d v12 = v1.cross(v2);

	const cv::Vec3d n1 = v12.cross(v1);
	const double D1 = -n1.dot(P1);

	const cv::Vec3d n2 = v12.cross(v2);
	const double D2 = -n2.dot(Q1);

	const double denom1 = n2.dot(abc1);
	const double denom2 = n1.dot(abc2);
	if (!std::isfinite(denom1) || !std::isfinite(denom2) || std::abs(denom1) <= 1e-12 || std::abs(denom2) <= 1e-12) {
		dist = std::numeric_limits<double>::quiet_NaN();
		return;
	}

	const double t1 = -(n2.dot(P1) + D2) / denom1;
	O1 = P1 + t1 * abc1;

	const double t2 = -(n1.dot(Q1) + D1) / denom2;
	O2 = Q1 + t2 * abc2;

	dist = cv::norm(O1 - O2);
}

inline double cameraDepth(const float* P, const cv::Vec3d& X) {
	return static_cast<double>(P[8]) * X[0] + static_cast<double>(P[9]) * X[1] + static_cast<double>(P[10]) * X[2] + static_cast<double>(P[11]);
}

inline double cameraDepth(const cv::Mat& P, const cv::Vec3d& X) {
	return cameraDepth(P.ptr<float>(), X);
}

inline double sinAngleVecs(const cv::Vec3d& a, const cv::Vec3d& b) {
	const double na = cv::norm(a);
	const double nb = cv::norm(b);
	if (!(na > 1e-12) || !(nb > 1e-12) || !std::isfinite(na) || !std::isfinite(nb)) return 0.0;
	const double s = cv::norm(a.cross(b)) / (na * nb);
	return std::isfinite(s) ? std::clamp(s, 0.0, 1.0) : 0.0;
}

inline bool interpPlaneNormal(const cv::Vec3d& C, const cv::Vec3d& P1, const cv::Vec3d& P2, cv::Vec3d& normal) {
	return ::interpPlaneNormal(C, P1, P2, normal);
}
} // namespace

void normalBuild(const std::vector<cv::Mat>& multiPoints, SFM_INFO& sfmInfo, const IMG_INFO& imgInfo, ARR_INFO& arrInfo) {
	std::cout << "Start Norm Build:..." << std::endl;
	auto start = std::chrono::high_resolution_clock::now();

	const int numCams = static_cast<int>(imgInfo.cameras.size());
	cv::Mat imageConnect = cv::Mat::zeros(numCams, numCams, CV_32SC1);
	for (int i = 0; i < sfmInfo.pairID.rows; i++) {
		int row = sfmInfo.pairID.at<float>(i, 0) - 1;
		int col = sfmInfo.pairID.at<float>(i, 1) - 1;
		if (row == -1 || col == -1)	continue;
		imageConnect.at<int>(row, col) = i + 1;
		imageConnect.at<int>(col, row) = i + 1;
	}

	arrInfo.meanArr = cv::Mat::zeros(sfmInfo.pairID.rows, numCams, CV_32FC3);
	arrInfo.stdArr = cv::Mat::zeros(sfmInfo.pairID.rows, numCams, CV_32FC3);

	std::vector<cv::Matx34d> camP(numCams);
	std::vector<cv::Matx33f> inverseCameras(numCams);
	std::vector<cv::Vec3f> camCenters(numCams);
	for (int c = 0; c < numCams; ++c) {
		const cv::Mat& cam = imgInfo.cameras[c];
		for (int r = 0; r < 3; ++r)
			for (int k = 0; k < 4; ++k)
				camP[c](r, k) = static_cast<double>(cam.at<float>(r, k));
		cv::Mat invC = cam.colRange(0, 3).inv();
		for (int r = 0; r < 3; ++r)
			for (int k = 0; k < 3; ++k)
				inverseCameras[c](r, k) = invC.at<float>(r, k);
		const cv::Mat& cen = imgInfo.centers[c];
		camCenters[c] = cv::Vec3f(cen.at<float>(0, 0), cen.at<float>(0, 1), cen.at<float>(0, 2));
	}

	struct WelfordStat {
		uint64_t count = 0;
		double mean[3] = { 0.0, 0.0, 0.0 };
		double M2[3] = { 0.0, 0.0, 0.0 };
	};
	const size_t totalCells = static_cast<size_t>(sfmInfo.pairID.rows) * static_cast<size_t>(numCams);
	std::vector<WelfordStat> stats(totalCells);
	std::array<std::mutex, 256> stripeLocks;

	const int nPts = static_cast<int>(multiPoints.size());
#pragma omp parallel for schedule(dynamic, 1)
	for (int i = 0; i < nPts; i++) {
		if (multiPoints[i].rows < 3) continue;
		const cv::Mat& subpoints = multiPoints[i];

		for (int indx_i = 0; indx_i < subpoints.rows; indx_i++) {
			const int idi = static_cast<int>(subpoints.at<float>(indx_i, 0));
			const float xi = subpoints.at<float>(indx_i, 1);
			const float yi = subpoints.at<float>(indx_i, 2);
			for (int indx_j = indx_i + 1; indx_j < subpoints.rows; indx_j++) {
				const int idj = static_cast<int>(subpoints.at<float>(indx_j, 0));
				const int pairID = imageConnect.at<int>(idi, idj) - 1;
				if (pairID == -1) continue;

				const cv::Vec3f re_pt = triangulatePointFast(
					camP[idi], camP[idj], xi, yi,
					subpoints.at<float>(indx_j, 1), subpoints.at<float>(indx_j, 2));

				for (int indx_k = 0; indx_k < subpoints.rows; indx_k++) {
					const int idk = static_cast<int>(subpoints.at<float>(indx_k, 0));
					if (idi == idk || idj == idk) continue;
					const cv::Vec3f& cen3 = camCenters[idk];
					const cv::Vec3f pt3(subpoints.at<float>(indx_k, 1), subpoints.at<float>(indx_k, 2), 1.0f);
					const cv::Vec3f ray = inverseCameras[idk] * pt3;
					const cv::Vec3f pt2l = pt2LineDisVec3f(re_pt, cen3, cen3 + 2.0f * ray);
					if (!std::isfinite(pt2l[0]) || !std::isfinite(pt2l[1]) || !std::isfinite(pt2l[2]))
						continue;

					std::lock_guard<std::mutex> guard(stripeLocks[pairID & 255]);
					WelfordStat& st = stats[static_cast<size_t>(pairID) * static_cast<size_t>(numCams) + static_cast<size_t>(idk)];
					st.count++;
					const double invN = 1.0 / static_cast<double>(st.count);
					for (int d = 0; d < 3; ++d) {
						const double x = static_cast<double>(pt2l[d]);
						const double delta = x - st.mean[d];
						st.mean[d] += delta * invN;
						const double delta2 = x - st.mean[d];
						st.M2[d] += delta * delta2;
					}
				}
			}
		}
	}

	for (int p = 0; p < sfmInfo.pairID.rows; ++p) {
		for (int k = 0; k < numCams; ++k) {
			const WelfordStat& st = stats[static_cast<size_t>(p) * static_cast<size_t>(numCams) + static_cast<size_t>(k)];
			if (st.count == 0) continue;
			cv::Vec3f& meanVec = arrInfo.meanArr.at<cv::Vec3f>(p, k);
			cv::Vec3f& stdVec = arrInfo.stdArr.at<cv::Vec3f>(p, k);
			for (int d = 0; d < 3; ++d) {
				meanVec[d] = static_cast<float>(st.mean[d]);
				stdVec[d] = st.count > 1 ? static_cast<float>(std::sqrt(st.M2[d] / static_cast<double>(st.count - 1))) : 0.0f;
			}
		}
	}
	arrInfo.distmean = medianStds(arrInfo.stdArr);
	std::cout << "distmean = " << arrInfo.distmean << std::endl;

	//saveMat(outfolder + "\\meanArr.m", arrInfo.meanArr);
	//saveMat(outfolder + "\\stdArr.m", arrInfo.stdArr);

	auto end = std::chrono::high_resolution_clock::now();
	double duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
	std::cout << "End Norm Build, time use: " << duration / 1000.0 << "s" << std::endl;
}

bool tringulate3Dline(
	float* cam2, float* M2, float* C2, float* line2,
	float* M1, float* C1, float* line1,
	float* pt3d1, float* pt3d2, float* maxcos, float* mindis)
{

	float* lpt1 = line1;
	float* lpt2 = line1 + 2;

	float* rpt1 = line2;
	float* rpt2 = line2 + 2;

	//plane
	float plane[4];
	float lf2[3];

	cross_v2(line2, lf2);
	line2_spaceplane(lf2, cam2, plane);

	float ray1[3], ray2[3];
	const float num = plane[0] * C1[0] + plane[1] * C1[1] + plane[2] * C1[2] + plane[3];

	//ray1
	solverAxb(M1, lpt1, ray1);

	if (1)
	{
		float sina = vectorPlaneSin_cpu(ray1, plane);
		// printf("sina %f\n",sina);
		if (sina < LINE_plane_sin_min)
			return false;
	}

	//ray and plane intersection (avoid dividing by plane[2])
	const float denom1 = dot_v3(ray1, plane);
	if (!std::isfinite(denom1) || std::abs(denom1) < 1e-12f)
		return false;
	const float t1 = num / denom1;
	pt3d1[0] = C1[0] - ray1[0] * t1;
	pt3d1[1] = C1[1] - ray1[1] * t1;
	pt3d1[2] = C1[2] - ray1[2] * t1;

	//ray2
	solverAxb(M1, lpt2, ray2);

	if (1)
	{
		float sina = vectorPlaneSin_cpu(ray2, plane);
		// printf("sina %f\n",sina);
		if (sina < LINE_plane_sin_min)
			return false;
	}

	//ray and plane intersection
	const float denom2 = dot_v3(ray2, plane);
	if (!std::isfinite(denom2) || std::abs(denom2) < 1e-12f)
		return false;
	const float t2 = num / denom2;
	pt3d2[0] = C1[0] - ray2[0] * t2;
	pt3d2[1] = C1[1] - ray2[1] * t2;
	pt3d2[2] = C1[2] - ray2[2] * t2;

	for (int k = 0; k < 3; ++k) {
		if (!std::isfinite(pt3d1[k]) || !std::isfinite(pt3d2[k]))
			return false;
	}

	const float z1_c1 = M1[2] * (pt3d1[0] - C1[0]) + M1[5] * (pt3d1[1] - C1[1]) + M1[8] * (pt3d1[2] - C1[2]);
	const float z2_c1 = M1[2] * (pt3d2[0] - C1[0]) + M1[5] * (pt3d2[1] - C1[1]) + M1[8] * (pt3d2[2] - C1[2]);
	const float z1_c2 = cam2[8] * pt3d1[0] + cam2[9] * pt3d1[1] + cam2[10] * pt3d1[2] + cam2[11];
	const float z2_c2 = cam2[8] * pt3d2[0] + cam2[9] * pt3d2[1] + cam2[10] * pt3d2[2] + cam2[11];
	if (!std::isfinite(z1_c1) || !std::isfinite(z2_c1) || !std::isfinite(z1_c2) || !std::isfinite(z2_c2) ||
		z1_c1 <= 1e-3f || z2_c1 <= 1e-3f || z1_c2 <= 1e-3f || z2_c2 <= 1e-3f)
		return false;

	float lineray[3];
	lineray[0] = pt3d2[0] - pt3d1[0];
	lineray[1] = pt3d2[1] - pt3d1[1];
	lineray[2] = pt3d2[2] - pt3d1[2];
	float cos1 = cos_vec3(lineray, ray1);
	float cos2 = cos_vec3(lineray, ray2);

	if (cos1 < 0)
		cos1 = -cos1;
	if (cos2 < 0)
		cos2 = -cos2;

	// point 2 plane dis
	float vv[4];
	equation_plane(C1[0], C1[1], C1[2], C2[0], C2[1], C2[2], pt3d1[0], pt3d1[1], pt3d1[2], vv);
	float p2p1 = point_plane_dis3d(pt3d2, vv);
	equation_plane(C1[0], C1[1], C1[2], C2[0], C2[1], C2[2], pt3d2[0], pt3d2[1], pt3d2[2], vv);
	float p2p2 = point_plane_dis3d(pt3d1, vv);

	*maxcos = max_2(cos1, cos2);
	*mindis = min_2(p2p1, p2p2);
	if (!std::isfinite(*maxcos) || *maxcos >= 0.9961947f)
		return false;

	return true;

}

cv::Mat triangulateLine(const cv::Mat& lineids, const cv::Mat& camids, const std::vector<cv::Mat>& cameras, const std::vector<cv::Mat>& centers, const std::vector<cv::Mat>& lines) {
	int camid1 = static_cast<int>(camids.at<float>(0, 0));
	int lineid1 = static_cast<int>(lineids.at<float>(0, 0));
	const cv::Mat line1 = lines[camid1].row(lineid1).colRange(0, 4);
	const cv::Mat& cen1 = centers[camid1];
	cv::Mat Mt1 = cameras[camid1].rowRange(0, 3).colRange(0, 3).t();

	int camid2 = static_cast<int>(camids.at<float>(0, 1));
	int lineid2 = static_cast<int>(lineids.at<float>(0, 1));
	const cv::Mat line2 = lines[camid2].row(lineid2).colRange(0, 4);
	const cv::Mat& cen2 = centers[camid2];
	cv::Mat Mt2 = cameras[camid2].rowRange(0, 3).colRange(0, 3).t();
	const cv::Mat& cam2 = cameras[camid2];

	float pt3d1[3] = { 0,0,0 };
	float pt3d2[3] = { 0,0,0 };
	float mindis = 0;
	float maxcos = 0;

	bool re = tringulate3Dline((float*)cam2.data, (float*)Mt2.data, (float*)cen2.data, (float*)line2.data,
		(float*)Mt1.data, (float*)cen1.data, (float*)line1.data, pt3d1, pt3d2, &maxcos, &mindis);

	cv::Mat l3d = (cv::Mat_<float>(1, 9) << pt3d1[0], pt3d1[1], pt3d1[2], pt3d2[0], pt3d2[1], pt3d2[2], re, maxcos, mindis);

	return l3d;
}

void adaptiveClusterFast(const IMG_INFO& imgInfo, const std::vector<cv::Matx33f>& camInvs, const std::vector<cv::Vec3d>& camCenters,
	const cv::Mat& camid, const cv::Mat& lineid, const cv::Mat& counters, const cv::Mat& meanArr, const cv::Mat& stdArr,
	cv::Mat& lines3D, cv::Mat& clusters, cv::Mat& meaningFulCluster, cv::Mat& scores) {
	size_t clusterSize = counters.rows;
	lines3D = cv::Mat::zeros(clusterSize, 9, CV_32FC1);
	scores = cv::Mat::ones(clusterSize, 1, CV_32FC1) * -999;
	clusters = cv::Mat::zeros(clusterSize, lineid.cols, CV_8UC1);
	clusters.colRange(0, 2) = 1.0;

	meaningFulCluster = cv::Mat();
	clusters.copyTo(meaningFulCluster);

	std::vector<float> ps_vector;
	std::vector<int> subind;
	std::vector<int> indices;
	std::vector<float> ps_sort;
	static const double invSqrt2 = 1.0 / std::sqrt(2.0);

	for (int i = 0; i < static_cast<int>(clusterSize); i++) {

		int cc = 0;
		try
		{
			auto counter = counters.at<float>(i, 0);
			if (counter <= 2) continue;

			cv::Mat mainlineid = lineid.row(i).colRange(0, 2);
			cv::Mat maincamid = camid.row(i).colRange(0, 2);

			const int totalCount = static_cast<int>(counter);
			const float* sublinePtr = lineid.ptr<float>(i) + 2;
			const float* subcamPtr = camid.ptr<float>(i) + 2;
			const int subCols = totalCount - 2;

			cv::Mat l3d = triangulateLine(mainlineid, maincamid, imgInfo.cameras, imgInfo.centers, imgInfo.lines);

			l3d.copyTo(lines3D.row(i));
			if (l3d.at<float>(0, 6) == 0) continue;
			const cv::Vec3d P1(l3d.at<float>(0, 0), l3d.at<float>(0, 1), l3d.at<float>(0, 2));
			const cv::Vec3d P2(l3d.at<float>(0, 3), l3d.at<float>(0, 4), l3d.at<float>(0, 5));
			const cv::Vec3d vec1 = P1 - P2;
			const double len = cv::norm(vec1);
			if (!(len > 0.0) || !std::isfinite(len)) continue;

			ps_vector.resize(subCols);
			subind.resize(subCols);

			for (int j = 0; j < subCols; j++) {
				const int subCam = static_cast<int>(subcamPtr[j]);
				const int subLine = static_cast<int>(sublinePtr[j]);
				const cv::Vec3f& mean3 = meanArr.at<cv::Vec3f>(subCam, 0);
				const cv::Vec3f& std3 = stdArr.at<cv::Vec3f>(subCam, 0);

				if (!(std3[0] > 0.0f && std3[1] > 0.0f && std3[2] > 0.0f &&
					std::isfinite(std3[0]) && std::isfinite(std3[1]) && std::isfinite(std3[2])))
					continue;
				if (cameraDepth(imgInfo.cameras[subCam], P1) <= 1e-3 ||
					cameraDepth(imgInfo.cameras[subCam], P2) <= 1e-3)
					continue;

				const float* linePtr = imgInfo.lines[subCam].ptr<float>(subLine);
				const cv::Vec3d& cenj = camCenters[subCam];
				const cv::Vec3f ray1f = camInvs[subCam] * cv::Vec3f(linePtr[0], linePtr[1], 1.0f);
				const cv::Vec3f ray2f = camInvs[subCam] * cv::Vec3f(linePtr[2], linePtr[3], 1.0f);
				const cv::Vec3d ray1(ray1f[0], ray1f[1], ray1f[2]);
				const cv::Vec3d ray2(ray2f[0], ray2f[1], ray2f[2]);

				cv::Vec3d O1, a2, b2;
				double dist;
				line2lineDistFast(P1, P2, cenj, cenj + 10.0 * ray1, O1, a2, dist);
				if (!std::isfinite(dist) || cameraDepth(imgInfo.cameras[subCam], a2) <= 1e-3) continue;
				line2lineDistFast(P1, P2, cenj, cenj + 10.0 * ray2, O1, b2, dist);
				if (!std::isfinite(dist) || cameraDepth(imgInfo.cameras[subCam], b2) <= 1e-3) continue;
				const cv::Vec3d vec2 = a2 - b2;
				const double ang = calculateAngle(vec1, vec2);
				const double norm3Std = std::sqrt(9.0 * (static_cast<double>(std3[0]) * std3[0] +
					static_cast<double>(std3[1]) * std3[1] + static_cast<double>(std3[2]) * std3[2]));
				const double maxang = std::atan(norm3Std / len);
				if (!std::isfinite(ang) || !std::isfinite(maxang) || maxang <= 0 ||
					ang > maxang || ang < 0) continue;

				const cv::Vec3d err1d = pt2LineDisVec3d(a2, P1, P2);
				const cv::Vec3f err1(static_cast<float>(err1d[0]), static_cast<float>(err1d[1]), static_cast<float>(err1d[2]));
				if (err1[0] > mean3[0] + 3 * std3[0] || err1[0] < mean3[0] - 3 * std3[0] ||
					err1[1] > mean3[1] + 3 * std3[1] || err1[1] < mean3[1] - 3 * std3[1] ||
					err1[2] > mean3[2] + 3 * std3[2] || err1[2] < mean3[2] - 3 * std3[2])
					continue;

				const cv::Vec3d err2d = pt2LineDisVec3d(b2, P1, P2);
				const cv::Vec3f err2(static_cast<float>(err2d[0]), static_cast<float>(err2d[1]), static_cast<float>(err2d[2]));
				if (err2[0] > mean3[0] + 3 * std3[0] || err2[0] < mean3[0] - 3 * std3[0] ||
					err2[1] > mean3[1] + 3 * std3[1] || err2[1] < mean3[1] - 3 * std3[1] ||
					err2[2] > mean3[2] + 3 * std3[2] || err2[2] < mean3[2] - 3 * std3[2])
					continue;

				double p1 = 1.0;
				for (int d = 0; d < 3; ++d) {
					const double errMax = std::max(std::abs(static_cast<double>(err1[d])), std::abs(static_cast<double>(err2[d])));
					const double z = (errMax - static_cast<double>(mean3[d])) / static_cast<double>(std3[d]);
					p1 *= 0.5 * std::erfc(-z * invSqrt2);
				}
				const double p2 = ang / maxang;
				const double p = p1 * p2;
				if (!std::isfinite(p)) continue;
				const float probability = std::clamp(static_cast<float>(p),
					std::numeric_limits<float>::min(), std::nextafter(1.0f, 0.0f));

				ps_vector[cc] = probability;
				clusters.at<uchar>(i, j + 2) = 1;
				subind[cc] = j;
				cc += 1;
			}
		}
		catch (...)
		{
			std::cerr << "mvncdf failed: unknown error" << std::endl;
			continue;
		}

		if (cc < 2) continue;

		indices.resize(cc);
		for (int k = 0; k < cc; ++k) {
			indices[k] = k;
		}

		std::sort(indices.begin(), indices.end(), [&ps_vector](int i1, int i2) {
			return ps_vector[i1] < ps_vector[i2];
		});

		ps_sort.resize(cc);
		for (int k = 0; k < cc; ++k) {
			ps_sort[k] = ps_vector[indices[k]];
		}

		double bestnfa = -999;
		double logn = 1;
		int bestj = 1;
		for (int j = 0; j < cc; j++) {
			float nfai = nfa(cc, j + 1, ps_sort[j], logn);
			if (nfai > bestnfa) {
				bestnfa = nfai;
				bestj = j;
			}
		}

		if (!(bestnfa > 0.0)) continue;

		const cv::Vec3d P1(lines3D.at<float>(i, 0), lines3D.at<float>(i, 1), lines3D.at<float>(i, 2));
		const cv::Vec3d P2(lines3D.at<float>(i, 3), lines3D.at<float>(i, 4), lines3D.at<float>(i, 5));
		const int mainCam0 = static_cast<int>(camid.at<float>(i, 0));
		const int mainCam1 = static_cast<int>(camid.at<float>(i, 1));
		const float* subcamPtr = camid.ptr<float>(i) + 2;
		std::vector<cv::Vec3d> selectedSupportCenters;
		selectedSupportCenters.reserve(bestj + 1);
		for (int j = 0; j < bestj + 1; j++) {
			const int subCam = static_cast<int>(subcamPtr[subind[indices[j]]]);
			if (subCam >= 0 && subCam < static_cast<int>(camCenters.size()))
				selectedSupportCenters.push_back(camCenters[subCam]);
		}
		const int planeTier = planeSupportTier(P1, P2, camCenters[mainCam0], camCenters[mainCam1],
			selectedSupportCenters, LINE_MIN_THIRD_PLANE_SIN);
		if (planeTier == 0)
			continue;

		// Prioritize full >=3-plane candidates over 2-plane outer-edge fallbacks in greedy assignment
		// so weak 2-plane oblique pairs cannot steal 2D segments from strong 3-plane building tracks.
		scores.at<float>(i, 0) = (planeTier == 2) ? static_cast<float>(bestnfa) : (0.25f * static_cast<float>(bestnfa));

		for (int j = 0; j < bestj + 1; j++) {
			meaningFulCluster.at<uchar>(i, subind[indices[j]] + 2) = 1;
		}
	}
}

void greedAssign(const std::vector<cv::Mat>& lines3D_vec, std::vector<cv::Mat>& clusters_vec,
	const std::vector<cv::Mat>& meaningFulCluster_vec, std::vector<cv::Mat>& scores_vec,
	const SFM_INFO& sfmInfo, const IMG_INFO& imgInfo, SPACE_REC& spaceRec) {
	struct Candidate {
		int group;
		int row;
		float score;
	};
	std::vector<Candidate> candidates;
	for (int group = 0; group < static_cast<int>(scores_vec.size()); ++group) {
		for (int row = 0; row < scores_vec[group].rows; ++row) {
			const float score = scores_vec[group].at<float>(row);
			if (score != -999 && std::isfinite(score))
				candidates.push_back({ group, row, score });
		}
	}
	std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
		if (a.score != b.score) return a.score > b.score;
		if (a.group != b.group) return a.group < b.group;
		return a.row < b.row;
	});
	std::cout << "Greedy assignment candidates: " << candidates.size() << std::endl;

	std::vector<cv::Mat> used_lines(imgInfo.lines.size());
	for (size_t camera = 0; camera < imgInfo.lines.size(); ++camera)
		used_lines[camera] = cv::Mat::zeros(imgInfo.lines[camera].rows, 1, CV_8UC1);

	std::vector<Candidate> selected;
	selected.reserve(std::min(candidates.size(), size_t(65536)));
	for (const Candidate& candidate : candidates) {
		const int group = candidate.group;
		const int row = candidate.row;
		const int count = static_cast<int>(sfmInfo.counters[group].at<float>(row, 0));
		const cv::Mat membership = meaningFulCluster_vec[group].row(row);
		const cv::Mat cameras = sfmInfo.camID[group].row(row);
		const cv::Mat lines = sfmInfo.lineID[group].row(row);

		bool available = true;
		for (int j = 0; j < count; ++j) {
			if (membership.at<uchar>(j) == 0) continue;
			const int camera = static_cast<int>(cameras.at<float>(j));
			const int line = static_cast<int>(lines.at<float>(j));
			if (camera < 0 || camera >= static_cast<int>(used_lines.size()) ||
				line < 0 || line >= used_lines[camera].rows ||
				used_lines[camera].at<uchar>(line) != 0) {
				available = false;
				break;
			}
		}
		if (!available) continue;
		for (int j = 0; j < count; ++j) {
			if (membership.at<uchar>(j) == 0) continue;
			const int camera = static_cast<int>(cameras.at<float>(j));
			const int line = static_cast<int>(lines.at<float>(j));
			used_lines[camera].at<uchar>(line) = 1;
		}
		selected.push_back(candidate);
	}
	std::cout << "Greedy assignment selected: " << selected.size() << std::endl;

	// Candidate masks are no longer needed; release them before allocating output rows.
	std::vector<cv::Mat>().swap(clusters_vec);
	std::vector<cv::Mat>().swap(scores_vec);
	std::vector<Candidate>().swap(candidates);
	if (selected.empty()) return;

	const int rows = static_cast<int>(selected.size());
	int width = 0;
	for (const Candidate& candidate : selected)
		width = std::max(width, static_cast<int>(sfmInfo.counters[candidate.group].at<float>(candidate.row, 0)));
	spaceRec.lines3D.create(rows, 9, CV_32FC1);
	spaceRec.camid.create(rows, width, CV_32FC1);
	spaceRec.lineid.create(rows, width, CV_32FC1);
	spaceRec.counters.create(rows, 1, CV_32FC1);
	spaceRec.clusters.create(rows, width, CV_32FC1);
	for (int output_row = 0; output_row < rows; ++output_row) {
		const int group = selected[output_row].group;
		const int row = selected[output_row].row;
		lines3D_vec[group].row(row).copyTo(spaceRec.lines3D.row(output_row));
		sfmInfo.camID[group].row(row).colRange(0, width).copyTo(spaceRec.camid.row(output_row));
		sfmInfo.lineID[group].row(row).colRange(0, width).copyTo(spaceRec.lineid.row(output_row));
		sfmInfo.counters[group].row(row).copyTo(spaceRec.counters.row(output_row));
		cv::Mat output_cluster = spaceRec.clusters.row(output_row);
		meaningFulCluster_vec[group].row(row).colRange(0, width).convertTo(output_cluster, CV_32FC1);
	}
}

void callAdaptiveLineCluster(SFM_INFO& sfmInfo, const IMG_INFO& imgInfo, ARR_INFO& arrInfo, SPACE_REC& spaceRec) {
	std::cout << std::endl;
	std::cout << "Start Adaptive Line Cluster:..." << std::endl;
	auto start = std::chrono::high_resolution_clock::now();

	const int numCams = static_cast<int>(imgInfo.cameras.size());
	std::vector<cv::Matx33f> camInvs(numCams);
	std::vector<cv::Vec3d> camCenters(numCams);
	for (int c = 0; c < numCams; ++c) {
		cv::Mat invC = imgInfo.cameras[c].colRange(0, 3).inv();
		for (int r = 0; r < 3; ++r)
			for (int k = 0; k < 3; ++k)
				camInvs[c](r, k) = invC.at<float>(r, k);
		const cv::Mat& cen = imgInfo.centers[c];
		camCenters[c] = cv::Vec3d(cen.at<float>(0, 0), cen.at<float>(0, 1), cen.at<float>(0, 2));
	}

	std::vector<cv::Mat> line3Ds; line3Ds.resize(sfmInfo.counters.size());
	std::vector<cv::Mat> clusters; clusters.resize(sfmInfo.counters.size());
	std::vector<cv::Mat> meaningFulClusters; meaningFulClusters.resize(sfmInfo.counters.size());
	std::vector<cv::Mat> scores; scores.resize(sfmInfo.counters.size());
	const int nGroups = static_cast<int>(sfmInfo.counters.size());
#pragma omp parallel for schedule(dynamic, 1)
	for (int i = 0; i < nGroups; i++) {
		if (sfmInfo.counters[i].empty()) continue;
		cv::Mat meanA = arrInfo.meanArr.row(i);
		meanA = meanA.reshape(1, meanA.rows * meanA.cols);
		cv::Mat stdA = arrInfo.stdArr.row(i);
		stdA = stdA.reshape(1, stdA.rows * stdA.cols);

		adaptiveClusterFast(imgInfo, camInvs, camCenters, sfmInfo.camID[i], sfmInfo.lineID[i], sfmInfo.counters[i], meanA, stdA,
			line3Ds[i], clusters[i], meaningFulClusters[i], scores[i]);
	}
	std::cout << "Adaptive clustering complete; starting greedy assignment" << std::endl;
	greedAssign(line3Ds, clusters, meaningFulClusters, scores, sfmInfo, imgInfo, spaceRec);

	auto end = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
	std::cout << "End Adaptive Line Cluster, time use: " << duration / 1000.0 << "s" << std::endl;

}

std::vector<cv::Mat> extractImageLines(const IMG_INFO& imgInfo, const SPACE_REC& spaceRec) {
	std::vector<std::vector<cv::Vec2f>> perCam(imgInfo.cameras.size());
	for (int i = 0; i < spaceRec.camid.rows; i++) {
		const int cnt = static_cast<int>(spaceRec.counters.at<float>(i));
		const float* cluPtr = spaceRec.clusters.ptr<float>(i);
		const float* camPtr = spaceRec.camid.ptr<float>(i);
		const float* linePtr = spaceRec.lineid.ptr<float>(i);
		for (int j = 0; j < cnt; j++) {
			if (cluPtr[j] == 0) continue;
			const int cid = static_cast<int>(camPtr[j]);
			perCam[cid].emplace_back(linePtr[j], static_cast<float>(i));
		}
	}
	std::vector<cv::Mat> etlines(imgInfo.cameras.size());
	for (size_t c = 0; c < perCam.size(); ++c) {
		if (!perCam[c].empty()) {
			etlines[c] = cv::Mat(static_cast<int>(perCam[c].size()), 2, CV_32FC1, perCam[c].data()).clone();
		}
	}
	return etlines;
}

// Function to normalize vectors
cv::Mat normalizeVectors(const cv::Mat& vecs) {
	cv::Mat normVecs = vecs.clone();
	for (int i = 0; i < vecs.rows; ++i) {
		cv::normalize(normVecs.row(i), normVecs.row(i));
	}
	return normVecs;
}

// Distance evaluation function
std::vector<bool> evalLineFcn(const cv::Mat& model, const cv::Mat& vecs, double maxDistance, double& accDis) {
	cv::Mat dotProducts = vecs * model.t();
	std::vector<bool> inliers(dotProducts.rows);
	accDis = 0.0;
	for (int i = 0; i < dotProducts.rows; ++i) {
		double val = std::clamp(static_cast<double>(std::abs(dotProducts.at<float>(i, 0))), -1.0, 1.0);
		double distance = std::acos(val);
		//inliers[i] = distance < maxDistance;

		if (distance < maxDistance) {
			inliers[i] = true;
			accDis += distance;
		}
		else {
			inliers[i] = false;
			accDis += maxDistance;
		}
	}
	return inliers;
}

cv::Mat fitLineFunction(const cv::Mat samples) {
	return samples;
}

int computeLoopNumber(int sampleSize, double confidence, int pointNum, int inlierNum) {
	if (inlierNum <= 0 || pointNum <= 0)
		return std::numeric_limits<int>::max();
	if (inlierNum >= pointNum)
		return 1;
	double inlierProbability = std::pow(((double)inlierNum / (double)pointNum), sampleSize);
	if (!std::isfinite(inlierProbability) || inlierProbability <= 0.0)
		return std::numeric_limits<int>::max();
	if (inlierProbability >= 1.0)
		return 1;
	double num = std::log10(1 - confidence);
	double den = std::log10(1 - inlierProbability);
	if (!std::isfinite(den) || den == 0.0)
		return std::numeric_limits<int>::max();
	double loops = num / den;
	if (!std::isfinite(loops) || loops >= static_cast<double>(std::numeric_limits<int>::max()))
		return std::numeric_limits<int>::max();
	return std::max(1, static_cast<int>(std::ceil(loops)));
}

// RANSAC function
bool ransac(const cv::Mat& vecs, cv::Mat& model, std::vector<bool>& inliers, int sampleSize, double maxDistance, double confidence, int in_maxIter, uint32_t seed = 42u) {
	const int nRows = vecs.rows;
	if (nRows <= 0) return false;
	const cv::Mat contiguousVecs = vecs.isContinuous() ? vecs : vecs.clone();
	const float* vecPtr = contiguousVecs.ptr<float>();

	int maxIter = in_maxIter;
	int bestInlierCount = 0;
	double bestInlierAccDis = maxDistance * static_cast<double>(nRows);
	float bestModelData[3] = { 0.0f, 0.0f, 0.0f };

	std::mt19937 gen(seed);
	std::uniform_int_distribution<int> dis(0, nRows - 1);
	const double cosMax = std::cos(maxDistance);

	std::vector<uint8_t> curInliers(nRows);
	std::vector<uint8_t> bestInliers(nRows, 0);

	for (int iter = 0; iter < maxIter; ++iter) {
		const int sampleIdx = dis(gen);
		const float mx = vecPtr[sampleIdx * 3 + 0];
		const float my = vecPtr[sampleIdx * 3 + 1];
		const float mz = vecPtr[sampleIdx * 3 + 2];

		double accDis = 0.0;
		int currentInlierCount = 0;
		for (int r = 0; r < nRows; ++r) {
			const float* vp = vecPtr + r * 3;
			const double ad = std::abs(static_cast<double>(vp[0]) * mx + static_cast<double>(vp[1]) * my + static_cast<double>(vp[2]) * mz);
			if (ad <= cosMax) {
				curInliers[r] = 0;
				accDis += maxDistance;
			}
			else {
				const double dist = std::acos(std::min(ad, 1.0));
				if (dist < maxDistance) {
					curInliers[r] = 1;
					accDis += dist;
					++currentInlierCount;
				}
				else {
					curInliers[r] = 0;
					accDis += maxDistance;
				}
			}
		}

		if (accDis < bestInlierAccDis) {
			bestInlierCount = currentInlierCount;
			bestInlierAccDis = accDis;
			bestModelData[0] = mx;
			bestModelData[1] = my;
			bestModelData[2] = mz;
			bestInliers.swap(curInliers);
			maxIter = std::min(computeLoopNumber(sampleSize, confidence, vecs.rows, bestInlierCount), maxIter);//��̬�����������
			if (currentInlierCount > vecs.rows * confidence) {
				break;
			}
		}
	}

	if (bestInlierCount > 0) {
		model = (cv::Mat_<float>(1, 3) << bestModelData[0], bestModelData[1], bestModelData[2]);
		inliers.resize(nRows);
		for (int r = 0; r < nRows; ++r)
			inliers[r] = (bestInliers[r] != 0);
		return true;
	}
	return false;
}

void ransacLines(const cv::Mat& lines3d, PARAMS param, cv::Mat& inlierIdx, std::vector<cv::Mat>& models, uint32_t imgSeed = 0u) {

	if (lines3d.rows < 5)
		return;

	cv::Mat vecs = lines3d.colRange(0, 3) - lines3d.colRange(3, 6);

	vecs = normalizeVectors(vecs);
	inlierIdx = cv::Mat::zeros(vecs.rows, 1, CV_32S);
	models.clear();

	int cc = 0;
	std::vector<int> ids;
	ids.reserve(vecs.rows);
	while (true) {
		ids.clear();
		for (int i = 0; i < vecs.rows; ++i) {
			if (inlierIdx.at<int>(i) == 0) {
				ids.push_back(i);
			}
		}

		if (ids.empty()) break;
		cv::Mat remainingVecs(static_cast<int>(ids.size()), vecs.cols, vecs.type());
		for (size_t i = 0; i < ids.size(); ++i) {
			vecs.row(ids[i]).copyTo(remainingVecs.row(static_cast<int>(i)));
		}

		cv::Mat model;
		std::vector<bool> subInliers;
		const uint32_t seed = 42u + imgSeed * 1009u + static_cast<uint32_t>(cc) * 131u;
		bool found = ransac(remainingVecs, model, subInliers, 1, param.maxAng, 0.90, 1000, seed);

		if (!found) {
			break;
		}

		std::vector<int> ids_sub;
		for (size_t i = 0; i < subInliers.size(); ++i) {
			if (subInliers[i]) {
				ids_sub.push_back(ids[i]);
			}
		}

		if (ids_sub.size() < param.colinearNum) {
			break;
		}

		cc++;
		for (int idx : ids_sub) {
			inlierIdx.at<int>(idx) = cc;
		}
		models.push_back(model);

		if (0) {
			break;
		}
	}
}

inline double validateCellFast(const float* cam, const float* line, const cv::Point3d& p1, const cv::Point3d& p2, double thre) {
	const double rx1 = static_cast<double>(cam[0]) * p1.x + static_cast<double>(cam[1]) * p1.y + static_cast<double>(cam[2]) * p1.z + static_cast<double>(cam[3]);
	const double ry1 = static_cast<double>(cam[4]) * p1.x + static_cast<double>(cam[5]) * p1.y + static_cast<double>(cam[6]) * p1.z + static_cast<double>(cam[7]);
	const double rz1 = static_cast<double>(cam[8]) * p1.x + static_cast<double>(cam[9]) * p1.y + static_cast<double>(cam[10]) * p1.z + static_cast<double>(cam[11]);

	const double rx2 = static_cast<double>(cam[0]) * p2.x + static_cast<double>(cam[1]) * p2.y + static_cast<double>(cam[2]) * p2.z + static_cast<double>(cam[3]);
	const double ry2 = static_cast<double>(cam[4]) * p2.x + static_cast<double>(cam[5]) * p2.y + static_cast<double>(cam[6]) * p2.z + static_cast<double>(cam[7]);
	const double rz2 = static_cast<double>(cam[8]) * p2.x + static_cast<double>(cam[9]) * p2.y + static_cast<double>(cam[10]) * p2.z + static_cast<double>(cam[11]);

	if (!std::isfinite(rz1) || !std::isfinite(rz2) || rz1 <= 1e-4 || rz2 <= 1e-4)
		return 0.0;

	const double lf0 = ry1 * rz2 - rz1 * ry2;
	const double lf1 = rz1 * rx2 - rx1 * rz2;
	const double lf2 = rx1 * ry2 - ry1 * rx2;
	const double norm = std::hypot(lf0, lf1);
	if (!(norm > 0.0) || !std::isfinite(norm)) return 0.0;
	const double invNorm = 1.0 / norm;

	const double p2l1 = std::abs(static_cast<double>(line[0]) * lf0 + static_cast<double>(line[1]) * lf1 + lf2) * invNorm;
	if (p2l1 > thre) return 0.0;

	const double p2l2 = std::abs(static_cast<double>(line[2]) * lf0 + static_cast<double>(line[3]) * lf1 + lf2) * invNorm;
	if (p2l2 > thre) return 0.0;

	const double u1 = rx1 / rz1;
	const double v1 = ry1 / rz1;
	const double u2 = rx2 / rz2;
	const double v2 = ry2 / rz2;
	if (!std::isfinite(u1) || !std::isfinite(v1) || !std::isfinite(u2) || !std::isfinite(v2))
		return 0.0;
	float proj1[2] = { static_cast<float>(u1), static_cast<float>(v1) };
	float proj2[2] = { static_cast<float>(u2), static_cast<float>(v2) };
	float seg1[2] = { line[0], line[1] };
	float seg2[2] = { line[2], line[3] };
	if (!twoLines_intersec(proj1, proj2, seg1, seg2, 0.25f))
		return 0.0;

	return thre - std::max(p2l1, p2l2);
}

void validateInImage(const cv::Point3d& p1, const cv::Point3d& p2, const std::vector<cv::Mat>& cameras,
	const std::vector<cv::Mat>& centers, const std::vector<cv::Mat>& lines,
	const cv::Mat& camids, const cv::Mat& lineids, const cv::Mat& clusters, int counter, double threshold, double& score) {
	score = 0;
	const float* cluPtr = clusters.ptr<float>();
	const float* camPtr = camids.ptr<float>();
	const float* linePtr = lineids.ptr<float>();
	std::vector<cv::Vec3d> passingSupportCenters;
	passingSupportCenters.reserve(std::max(0, counter - 2));
	cv::Vec3d C0(0.0, 0.0, 0.0), C1(0.0, 0.0, 0.0);
	bool hasC0 = false, hasC1 = false;

	for (int i = 0; i < counter; i++) {
		if (cluPtr[i] == 0) {
			continue;
		}

		const int cid = static_cast<int>(camPtr[i]);
		const int lid = static_cast<int>(linePtr[i]);
		if (cid < 0 || cid >= static_cast<int>(cameras.size()) || cid >= static_cast<int>(centers.size())) {
			if (i == 0 || i == 1) {
				score = 0.0;
				return;
			}
			continue;
		}
		const double scoreCell = validateCellFast(cameras[cid].ptr<float>(), lines[cid].ptr<float>(lid), p1, p2, threshold);

		if (scoreCell == 0 && (i == 1 || i == 0)) {
			score = 0.0;
			return;
		}
		const cv::Mat& cen = centers[cid];
		const cv::Vec3d cVec(cen.at<float>(0, 0), cen.at<float>(0, 1), cen.at<float>(0, 2));
		if (i == 0) {
			C0 = cVec;
			hasC0 = true;
			continue;
		}
		if (i == 1) {
			C1 = cVec;
			hasC1 = true;
			continue;
		}
		if (scoreCell > 0.0) {
			score += scoreCell;
			passingSupportCenters.push_back(cVec);
		}
	}

	if (!(score > 0.0) || !hasC0 || !hasC1 || passingSupportCenters.empty()) {
		score = 0.0;
		return;
	}
	const cv::Vec3d P1(p1.x, p1.y, p1.z);
	const cv::Vec3d P2(p2.x, p2.y, p2.z);
	const cv::Vec3d mid = 0.5 * (P1 + P2);
	if (sinAngleVecs(P2 - P1, mid - C0) < LINE_RAY_SIN_MIN ||
		planeSupportTier(P1, P2, C0, C1, passingSupportCenters, LINE_MIN_THIRD_PLANE_SIN) == 0) {
		score = 0.0;
	}
}

#pragma region NLOPT_BLOCK

cv::Mat plucker_matrix(const cv::Mat& A, const cv::Mat& B) {
	return A * B.t() - B * A.t();
}

cv::Mat skewMat_inverse(const cv::Mat& M) {
	cv::Mat result = (cv::Mat_<float>(3, 1) << M.at<float>(2, 1), M.at<float>(0, 2), M.at<float>(1, 0));
	return result;
}

double validateInImage(const Eigen::Vector3d& p1, const Eigen::Vector3d& p2, const std::vector<Eigen::MatrixXd>& cameras,
	const std::vector<Eigen::MatrixXd>& lines, const Eigen::Vector2i& camids, const Eigen::Vector2i& lineids, const Eigen::VectorXd& clusters,
	int counter, double projdis) {
	// Placeholder implementation for validation logic
	return 1.0; // Return a dummy score
}

struct OptimizationData {
	cv::Point3d cen1;
	cv::Point3d ray1;
	cv::Point3d ray2;
	cv::Point3d vecModel;
	double scale;
	cv::Matx34d P[2];
	cv::Vec4d line2d[2];
};

double mmax_par(const std::vector<double>& x, std::vector<double>& grad, void* data) {
	OptimizationData* optData = static_cast<OptimizationData*>(data);
	cv::Point3d pt1 = optData->cen1 + x[0] * optData->ray1;
	cv::Point3d pt2 = optData->cen1 + x[1] * optData->ray2;
	cv::Point3d vec0 = pt1 - pt2;
	cv::Point3d crossv = vec0.cross(optData->vecModel);
	return crossv.dot(crossv) * optData->scale;
}

double mmax_var(const std::vector<double>& x, std::vector<double>& grad, void* data) {
	OptimizationData* optData = static_cast<OptimizationData*>(data);
	cv::Point3d pt1 = optData->cen1 + x[0] * optData->ray1;
	cv::Point3d pt2 = optData->cen1 + x[1] * optData->ray2;
	cv::Point3d vec0 = pt1 - pt2;
	const double d = vec0.dot(optData->vecModel);
	return d * d * optData->scale;
}

void mcon_dynamic(unsigned m, double* result, unsigned n, const double* x, double* grad, void* data) {
	(void)m;
	(void)n;
	(void)grad;
	OptimizationData* optData = static_cast<OptimizationData*>(data);
	const cv::Point3d pt1 = optData->cen1 + x[0] * optData->ray1;
	const cv::Point3d pt2 = optData->cen1 + x[1] * optData->ray2;
	const cv::Vec4d h1(pt1.x, pt1.y, pt1.z, 1.0);
	const cv::Vec4d h2(pt2.x, pt2.y, pt2.z, 1.0);

	for (int j = 0; j < 2; ++j) {
		const cv::Vec3d rp1 = optData->P[j] * h1;
		const cv::Vec3d rp2 = optData->P[j] * h2;
		const cv::Vec3d l = rp1.cross(rp2);
		const double n2 = l[0] * l[0] + l[1] * l[1];
		if (!(n2 > 1e-20) || !std::isfinite(n2)) {
			result[j * 2 + 0] = 1e6;
			result[j * 2 + 1] = 1e6;
			continue;
		}
		const double d1 = optData->line2d[j][0] * l[0] + optData->line2d[j][1] * l[1] + l[2];
		const double d2 = optData->line2d[j][2] * l[0] + optData->line2d[j][3] * l[1] + l[2];
		result[j * 2 + 0] = (d1 * d1) / n2 - 4.0;
		result[j * 2 + 1] = (d2 * d2) / n2 - 4.0;
	}
}

double nlopt_vecRefine3(const IMG_INFO& imgInfo, const SPACE_REC& spaceRec, int id, const cv::Mat& vecModel, PARAMS param, std::string cons,
	cv::Point3d& p1, cv::Point3d& p2) {

	auto cam1 = static_cast<int>(spaceRec.camid.at<float>(id, 0));
	const cv::Mat& cen1 = imgInfo.centers[cam1];

	OptimizationData optData;
	optData.cen1 = cv::Point3d(cen1.at<float>(0, 0), cen1.at<float>(0, 1), cen1.at<float>(0, 2));
	const cv::Point3d pt3d1(spaceRec.lines3D.at<float>(id, 0), spaceRec.lines3D.at<float>(id, 1), spaceRec.lines3D.at<float>(id, 2));
	const cv::Point3d pt3d2(spaceRec.lines3D.at<float>(id, 3), spaceRec.lines3D.at<float>(id, 4), spaceRec.lines3D.at<float>(id, 5));
	const cv::Point3d dvec1 = pt3d1 - optData.cen1;
	const cv::Point3d dvec2 = pt3d2 - optData.cen1;
	const double dist1 = cv::norm(dvec1);
	const double dist2 = cv::norm(dvec2);
	const double L0 = cv::norm(pt3d1 - pt3d2);
	const cv::Point3d rawModel(vecModel.at<float>(0, 0), vecModel.at<float>(0, 1), vecModel.at<float>(0, 2));
	const double modelNorm = cv::norm(rawModel);
	if (!(dist1 > 1e-9) || !(dist2 > 1e-9) || !(L0 > 1e-9) || !(modelNorm > 1e-12) ||
		!std::isfinite(dist1) || !std::isfinite(dist2) || !std::isfinite(L0) || !std::isfinite(modelNorm)) {
		return -1;
	}

	optData.ray1 = dvec1 * (1.0 / dist1);
	optData.ray2 = dvec2 * (1.0 / dist2);
	optData.vecModel = rawModel * (1.0 / modelNorm);
	optData.scale = 1.0 / std::max(1e-6, L0 * L0);

	const int c0 = static_cast<int>(spaceRec.camid.at<float>(id, 0));
	const int c1 = static_cast<int>(spaceRec.camid.at<float>(id, 1));
	const int l0 = static_cast<int>(spaceRec.lineid.at<float>(id, 0));
	const int l1 = static_cast<int>(spaceRec.lineid.at<float>(id, 1));
	const int cids[2] = { c0, c1 };
	const int lids[2] = { l0, l1 };
	for (int j = 0; j < 2; ++j) {
		const cv::Mat& Pj = imgInfo.cameras[cids[j]];
		for (int r = 0; r < 3; ++r)
			for (int k = 0; k < 4; ++k)
				optData.P[j](r, k) = static_cast<double>(Pj.at<float>(r, k));
		const float* lp = imgInfo.lines[cids[j]].ptr<float>(lids[j]);
		optData.line2d[j] = cv::Vec4d(lp[0], lp[1], lp[2], lp[3]);
	}

	std::vector<double> x = { dist1, dist2 };

	nlopt::opt opt(nlopt::LN_COBYLA, 2);
	if (cons == "var") {
		opt.set_min_objective(mmax_var, &optData);
	}
	else {
		opt.set_min_objective(mmax_par, &optData);
	}

	opt.set_lower_bounds({ 0.3 * dist1, 0.3 * dist2 });
	opt.set_upper_bounds({ 3.0 * dist1, 3.0 * dist2 });
	opt.add_inequality_mconstraint(mcon_dynamic, &optData, std::vector<double>(4, 1e-6));
	opt.set_xtol_rel(1e-4);
	opt.set_maxeval(200);

	try {
		double minf;
		nlopt::result result = opt.optimize(x, minf);
		(void)result;
	}
	catch (const nlopt::roundoff_limited&) {
		// Keep the best iterate achieved before roundoff limitation.
	}
	catch (const std::exception&) {
		return -1;
	}

	if (!std::isfinite(x[0]) || !std::isfinite(x[1]) || x[0] <= 0.0 || x[1] <= 0.0) {
		return -1;
	}

	double score = 0;
	p1 = optData.cen1 + x[0] * optData.ray1;
	p2 = optData.cen1 + x[1] * optData.ray2;
	validateInImage(p1, p2, imgInfo.cameras, imgInfo.centers, imgInfo.lines, spaceRec.camid.row(id),
		spaceRec.lineid.row(id), spaceRec.clusters.row(id), spaceRec.counters.at<float>(id, 0), param.projdis,
		score);
	return score;
}

#pragma endregion

cv::Mat colinearRefine(const IMG_INFO& imgInfo, const SPACE_REC& spaceRec, PARAMS param) {
	std::cout << std::endl;
	std::cout << "Start Colinear Refine:..." << std::endl;
	auto start = std::chrono::high_resolution_clock::now();

	std::vector<cv::Mat> etlines = extractImageLines(imgInfo, spaceRec);
	cv::Mat refLines = cv::Mat::zeros(spaceRec.lines3D.rows, 7, CV_32FC1);
	std::array<std::mutex, 256> refLocks;

	const int nImgs = static_cast<int>(etlines.size());
#pragma omp parallel for schedule(dynamic, 1)
	for (int i = 0; i < nImgs; i++) {
		if (etlines[i].empty()) continue;
		const int subRows = etlines[i].rows;
		cv::Mat sublines(subRows, spaceRec.lines3D.cols, CV_32FC1);
		for (int j = 0; j < subRows; j++) {
			spaceRec.lines3D.row(static_cast<int>(etlines[i].at<float>(j, 1))).copyTo(sublines.row(j));
		}

		cv::Mat inlierIdx;
		std::vector<cv::Mat> models;
		ransacLines(sublines, param, inlierIdx, models, static_cast<uint32_t>(i));

		for (int j = 0; j < static_cast<int>(models.size()); j++) {
			std::vector<int> id3s;
			for (int row = 0; row < inlierIdx.rows; row++) {
				if (inlierIdx.at<int>(row) == j + 1) {
					id3s.push_back(static_cast<int>(etlines[i].at<float>(row, 1)));
				}
			}

			for (int k = 0; k < static_cast<int>(id3s.size()); k++) {
				int l3id = id3s[k];

				cv::Point3d p1, p2;
				double score = nlopt_vecRefine3(imgInfo, spaceRec, l3id, models[j], param, "par", p1, p2);
				if (score <= 0.0) continue;
				std::lock_guard<std::mutex> lk(refLocks[l3id & 255]);
				if (refLines.at<float>(l3id, 0) < score) {
					float* dst = refLines.ptr<float>(l3id);
					dst[0] = static_cast<float>(score);
					dst[1] = static_cast<float>(p1.x);
					dst[2] = static_cast<float>(p1.y);
					dst[3] = static_cast<float>(p1.z);
					dst[4] = static_cast<float>(p2.x);
					dst[5] = static_cast<float>(p2.y);
					dst[6] = static_cast<float>(p2.z);
				}
			}
		}
	}

	auto end = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
	std::cout << "End Colinear Refine, time use: " << duration / 1000.0 << "s" << std::endl;
	return refLines;
}

inline bool fitPlaneFast(const float* l0, const float* l1, double& m0, double& m1, double& m2) {
	Eigen::Matrix<float, 4, 3> A;
	A(0, 0) = l0[0]; A(0, 1) = l0[1]; A(0, 2) = l0[2];
	A(1, 0) = l1[0]; A(1, 1) = l1[1]; A(1, 2) = l1[2];
	A(2, 0) = l0[3]; A(2, 1) = l0[4]; A(2, 2) = l0[5];
	A(3, 0) = l1[3]; A(3, 1) = l1[4]; A(3, 2) = l1[5];
	const Eigen::Vector4f b = Eigen::Vector4f::Constant(-1.0f);
	const Eigen::Vector3f model = Eigen::JacobiSVD<Eigen::Matrix<float, 4, 3>>(A, Eigen::ComputeFullU | Eigen::ComputeFullV).solve(b);
	m0 = static_cast<double>(model(0));
	m1 = static_cast<double>(model(1));
	m2 = static_cast<double>(model(2));
	const double norm2 = m0 * m0 + m1 * m1 + m2 * m2;
	return std::isfinite(norm2) && norm2 > 1e-20;
}

// RANSAC function
bool ransac2(const cv::Mat& vecs, cv::Mat& model, std::vector<bool>& inliers, int sampleSize, double maxDistance, double confidence, int in_maxIter, uint32_t seed = 1337u) {
	const int nRows = vecs.rows;
	if (nRows <= 0) return false;
	const cv::Mat contiguousVecs = vecs.isContinuous() ? vecs : vecs.clone();
	const int stride = contiguousVecs.cols;
	const float* vecPtr = contiguousVecs.ptr<float>();

	int bestInlierCount = 0;
	double bestInlierAccDis = maxDistance * static_cast<double>(nRows);
	double bestModelData[3] = { 0.0, 0.0, 0.0 };
	int maxIter = in_maxIter;
	std::mt19937 gen(seed);
	std::uniform_int_distribution<int> dis(0, nRows - 1);

	std::vector<uint8_t> curInliers(nRows);
	std::vector<uint8_t> bestInliers(nRows, 0);

	for (int iter = 0; iter < maxIter; ++iter) {
		const int idx0 = dis(gen);
		const int idx1 = dis(gen);
		double m0, m1, m2;
		if (!fitPlaneFast(vecPtr + idx0 * stride, vecPtr + idx1 * stride, m0, m1, m2))
			continue;

		const double invNorm2 = 1.0 / (m0 * m0 + m1 * m1 + m2 * m2);
		double accDis = 0.0;
		int currentInlierCount = 0;
		for (int r = 0; r < nRows; ++r) {
			const float* vp = vecPtr + r * stride;
			double a1 = static_cast<double>(vp[0]) * m0 + static_cast<double>(vp[1]) * m1 + static_cast<double>(vp[2]) * m2 + 1.0;
			a1 = (a1 * a1) * invNorm2;
			double a2 = static_cast<double>(vp[3]) * m0 + static_cast<double>(vp[4]) * m1 + static_cast<double>(vp[5]) * m2 + 1.0;
			a2 = (a2 * a2) * invNorm2;
			const double mx = std::max(a1, a2);
			if (mx < maxDistance) {
				curInliers[r] = 1;
				accDis += mx;
				++currentInlierCount;
			}
			else {
				curInliers[r] = 0;
				accDis += maxDistance;
			}
		}

		if (accDis < bestInlierAccDis) {
			bestInlierCount = currentInlierCount;
			bestInlierAccDis = accDis;
			bestModelData[0] = m0;
			bestModelData[1] = m1;
			bestModelData[2] = m2;
			bestInliers.swap(curInliers);
			maxIter = std::min(computeLoopNumber(sampleSize, confidence, vecs.rows, bestInlierCount), maxIter);//��̬�����������
			if (currentInlierCount > vecs.rows * confidence) {
				break;
			}
		}
	}

	if (bestInlierCount > 0) {
		model = (cv::Mat_<float>(4, 1) << static_cast<float>(bestModelData[0]), static_cast<float>(bestModelData[1]), static_cast<float>(bestModelData[2]), 1.0f);
		inliers.resize(nRows);
		for (int r = 0; r < nRows; ++r)
			inliers[r] = (bestInliers[r] != 0);
		return true;
	}
	return false;
}

void ransacPlanes(const cv::Mat& lines3d, PARAMS param, cv::Mat& inlierIdx, std::vector<cv::Mat>& models, uint32_t imgSeed = 0u) {
	double maxdistance = param.dist3D * param.dist3D;

	const cv::Mat& vecs = lines3d;

	inlierIdx = cv::Mat::zeros(vecs.rows, 1, CV_32S);
	models.clear();

	int cc = 0;
	std::vector<int> ids;
	ids.reserve(vecs.rows);
	while (true) {
		ids.clear();
		for (int i = 0; i < vecs.rows; ++i) {
			if (inlierIdx.at<int>(i) == 0) {
				ids.push_back(i);
			}
		}

		if (ids.empty()) break;
		cv::Mat remainingVecs(static_cast<int>(ids.size()), vecs.cols, vecs.type());
		for (size_t i = 0; i < ids.size(); ++i) {
			vecs.row(ids[i]).copyTo(remainingVecs.row(static_cast<int>(i)));
		}

		cv::Mat model;
		std::vector<bool> subInliers;
		const uint32_t seed = 1337u + imgSeed * 1009u + static_cast<uint32_t>(cc) * 131u;
		bool found = ransac2(remainingVecs, model, subInliers, 2, maxdistance, 0.90, 1000, seed);

		if (!found) {
			break;
		}

		std::vector<int> ids_sub;
		for (size_t i = 0; i < subInliers.size(); ++i) {
			if (subInliers[i]) {
				ids_sub.push_back(ids[i]);
			}
		}

		if (ids_sub.size() < param.coplanarNum) {
			break;
		}

		cc++;
		for (int idx : ids_sub) {
			inlierIdx.at<int>(idx) = cc;
		}
		models.push_back(model);

		if (0) {
			break;
		}
	}
}

cv::Mat rayInterPlane(cv::Mat rayVector, cv::Mat rayPoint, cv::Mat planeNormal, cv::Mat planePoint) {
	cv::Mat diff3 = rayPoint - planePoint;
	double prod1 = diff3.dot(planeNormal.t());
	double prod2 = rayVector.dot(planeNormal.t());
	if (!std::isfinite(prod1) || !std::isfinite(prod2) || std::abs(prod2) <= 1e-10 * cv::norm(rayVector) * cv::norm(planeNormal))
        return cv::Mat(1,3,CV_32FC1,cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
	double prod3 = prod1 / prod2;
	cv::Mat interPoint = rayPoint - rayVector * prod3;
	return interPoint;
}

cv::Mat coplanarRef(const IMG_INFO& imgInfo, const SPACE_REC& spaceRec, PARAMS param) {
	std::cout << std::endl;
	std::cout << "Start Coplanar Refine:..." << std::endl;
	auto start = std::chrono::high_resolution_clock::now();

	std::vector<cv::Mat> etlines = extractImageLines(imgInfo, spaceRec);
	cv::Mat refLines = cv::Mat::zeros(spaceRec.lines3D.rows, 10, CV_32FC1);
	std::array<std::mutex, 256> refLocks;

	std::vector<cv::Vec3d> camCenters(imgInfo.centers.size());
	for (size_t c = 0; c < imgInfo.centers.size(); ++c) {
		const cv::Mat& cen = imgInfo.centers[c];
		camCenters[c] = cv::Vec3d(cen.at<float>(0, 0), cen.at<float>(0, 1), cen.at<float>(0, 2));
	}

	const int nImgs = static_cast<int>(etlines.size());
#pragma omp parallel for schedule(dynamic, 1)
	for (int i = 0; i < nImgs; i++) {
		if (etlines[i].empty()) continue;
		const int subRows = etlines[i].rows;
		cv::Mat sublines(subRows, spaceRec.lines3D.cols, CV_32FC1);
		for (int j = 0; j < subRows; j++) {
			spaceRec.lines3D.row(static_cast<int>(etlines[i].at<float>(j, 1))).copyTo(sublines.row(j));
		}
		cv::Mat inlierIdx;
		std::vector<cv::Mat> models;
		ransacPlanes(sublines, param, inlierIdx, models, static_cast<uint32_t>(i));

		for (int j = 0; j < static_cast<int>(models.size()); j++) {
			std::vector<int> id3s;
			for (int row = 0; row < inlierIdx.rows; row++) {
				if (inlierIdx.at<int>(row) == j + 1) {
					id3s.push_back(static_cast<int>(etlines[i].at<float>(row, 1)));
				}
			}

			const cv::Mat& plane = models[j];
			const cv::Vec3d normal(plane.at<float>(0, 0), plane.at<float>(1, 0), plane.at<float>(2, 0));
			const double norm2 = normal.dot(normal);
			if (!std::isfinite(norm2) || norm2 < 1e-20) continue;
			const double nNorm = std::sqrt(norm2);
			const double planeD = static_cast<double>(plane.at<float>(3, 0));
			const cv::Vec3d planePt = (-planeD / norm2) * normal;

			for (int k = 0; k < static_cast<int>(id3s.size()); k++) {
				int l3id = id3s[k];

				int cam1 = static_cast<int>(spaceRec.camid.at<float>(l3id, 0));
				const cv::Vec3d& cen1 = camCenters[cam1];
				const float* row3d = spaceRec.lines3D.ptr<float>(l3id);

				const cv::Vec3d ray1(static_cast<double>(row3d[0]) - cen1[0], static_cast<double>(row3d[1]) - cen1[1], static_cast<double>(row3d[2]) - cen1[2]);
				const cv::Vec3d ray2(static_cast<double>(row3d[3]) - cen1[0], static_cast<double>(row3d[4]) - cen1[1], static_cast<double>(row3d[5]) - cen1[2]);

				const cv::Vec3d diff3 = cen1 - planePt;
				const double prod1 = diff3.dot(normal);
				const double prod2_1 = ray1.dot(normal);
				const double prod2_2 = ray2.dot(normal);
				if (!std::isfinite(prod1) || !std::isfinite(prod2_1) || !std::isfinite(prod2_2) ||
					std::abs(prod2_1) <= LINE_plane_sin_min * cv::norm(ray1) * nNorm ||
					std::abs(prod2_2) <= LINE_plane_sin_min * cv::norm(ray2) * nNorm)
					continue;

				const double s1 = -(prod1 / prod2_1);
				const double s2 = -(prod1 / prod2_2);
				if (!std::isfinite(s1) || !std::isfinite(s2) ||
					s1 < 0.2 || s1 > 3.0 || s2 < 0.2 || s2 > 3.0)
					continue;

				const cv::Vec3d ip1 = cen1 + s1 * ray1;
				const cv::Vec3d ip2 = cen1 + s2 * ray2;
				if (!std::isfinite(ip1[0]) || !std::isfinite(ip1[1]) || !std::isfinite(ip1[2]) ||
					!std::isfinite(ip2[0]) || !std::isfinite(ip2[1]) || !std::isfinite(ip2[2]))
					continue;

				cv::Point3d p1(ip1[0], ip1[1], ip1[2]);
				cv::Point3d p2(ip2[0], ip2[1], ip2[2]);

				double score = 0;
				validateInImage(p1, p2, imgInfo.cameras, imgInfo.centers, imgInfo.lines, spaceRec.camid.row(l3id),
					spaceRec.lineid.row(l3id), spaceRec.clusters.row(l3id), static_cast<int>(spaceRec.counters.at<float>(l3id)), param.projdis,
					score);
				if (score <= 0.0) continue;

				std::lock_guard<std::mutex> lk(refLocks[l3id & 255]);
				if (refLines.at<float>(l3id, 0) < score) {
					float* dst = refLines.ptr<float>(l3id);
					dst[0] = static_cast<float>(score);
					dst[1] = static_cast<float>(p1.x);
					dst[2] = static_cast<float>(p1.y);
					dst[3] = static_cast<float>(p1.z);
					dst[4] = static_cast<float>(p2.x);
					dst[5] = static_cast<float>(p2.y);
					dst[6] = static_cast<float>(p2.z);
					dst[7] = static_cast<float>(normal[0]);
					dst[8] = static_cast<float>(normal[1]);
					dst[9] = static_cast<float>(normal[2]);
				}
			}
		}
	}
	auto end = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
	std::cout << "End Coplanar Refine, time use: " << duration / 1000.0 << "s" << std::endl;
	return refLines;
}

void divideSpaceLine(cv::Mat& r_control3D, cv::Mat& r_reviseID, const cv::Mat& colinearRef, const cv::Mat& planeRef) {
	std::cout << std::endl;
	std::cout << "Start Divide Space Line:..." << std::endl;
	auto start = std::chrono::high_resolution_clock::now();

	cv::Mat control3D = cv::Mat::zeros(colinearRef.rows, 7, CV_32FC1);
	cv::Mat reviseID = cv::Mat::zeros(colinearRef.rows, 1, CV_32FC1);
	int cc = 0;
	int rcc = 0;
	for (int i = 0; i < colinearRef.rows; i++) {
		double vs = 0;
		int id = -1;
		if (colinearRef.at<float>(i, 0) > planeRef.at<float>(i, 0)) {
			id = 0;
			vs = colinearRef.at<float>(i, 0);
		}
		else {
			id = 1;
			vs = planeRef.at<float>(i, 0);
		}

		if (vs == 0) {
			reviseID.at<float>(rcc, 0) = i;
			rcc++;
			continue;
		}

		if (id == 0) {
			control3D.at<float>(cc, 0) = i;
			colinearRef.row(i).colRange(1, colinearRef.cols).copyTo(control3D.row(cc).colRange(1, 7));
			cc++;
		}
		if (id == 1) {
			control3D.at<float>(cc, 0) = i;
			planeRef.row(i).colRange(1, 7).copyTo(control3D.row(cc).colRange(1, 7));
			cc++;
		}

	}
	control3D.rowRange(0, cc).copyTo(r_control3D);
	reviseID.rowRange(0, rcc).copyTo(r_reviseID);

	auto end = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
	std::cout << "End Divide Space Line, time use: " << duration / 1000.0 << "s" << std::endl;
}

namespace {
void safeLineKnn(const cv::Mat& samples, const cv::Mat& queries, cv::Mat& ids, cv::Mat& distances, int requested) {
    const int k=std::min(requested,samples.rows);
    if(k<=0 || queries.empty()) {ids.release();distances.release();return;}
    if(!cv::checkRange(samples) || !cv::checkRange(queries)) throw std::runtime_error("Nonfinite 3D KNN input");
    try {cv::flann::Index tree(samples,cv::flann::KDTreeIndexParams(6)); tree.knnSearch(queries,ids,distances,k,cv::flann::SearchParams(64));}
    catch(const cv::Exception&) {cv::flann::Index tree(samples,cv::flann::LinearIndexParams());tree.knnSearch(queries,ids,distances,k,cv::flann::SearchParams());}
}
}

cv::Mat lineGrow1(const IMG_INFO& imgInfo, const SPACE_REC& spaceRec, const cv::Mat& control3D, const cv::Mat& reviseID, PARAMS param) {
	if (control3D.empty() || reviseID.empty()) return cv::Mat::zeros(spaceRec.lines3D.rows, 7, CV_32FC1);
	cv::Mat reviseline;

	for (int i = 0; i < reviseID.rows; i++) {
		reviseline.push_back(spaceRec.lines3D.row(reviseID.at<float>(i, 0)));
	}

	cv::Mat searchMat = (control3D.colRange(1, 4) + control3D.colRange(4, 7)) / 2;
	cv::Mat vecs = control3D.colRange(1, 4) - control3D.colRange(4, 7);
	cv::Mat queriesMat = (reviseline.colRange(0, 3) + reviseline.colRange(3, 6)) / 2;

	cv::Mat vecDist, vecIndx;
	cv::flann::KDTreeIndexParams  indexParams(6);
	

	cv::flann::SearchParams knn_params(64);

	int knnum = 20;
	knnum = std::min(knnum, searchMat.rows);

	safeLineKnn(searchMat, queriesMat, vecIndx, vecDist, knnum);

	cv::Mat reviseRes = cv::Mat::zeros(spaceRec.lines3D.rows, 7, CV_32FC1);

#pragma omp parallel for schedule(dynamic, 1)
	for (int i = 0; i < reviseID.rows; i++) {
		const int revRow = static_cast<int>(reviseID.at<float>(i, 0));
		cv::Mat l3d1 = spaceRec.lines3D.row(revRow);
		cv::Mat vec1 = l3d1.colRange(0, 3) - l3d1.colRange(3, 6);
		double maxscore = 0;
		cv::Point3d mp1, mp2;
		for (int j = 0; j < vecIndx.cols; j++) {
			int idbase = vecIndx.at<int>(i, j);
			cv::Mat vec2 = vecs.row(idbase);
			const double denom = cv::norm(vec1) * cv::norm(vec2);
			if (denom <= 0.0) continue;
			if (std::acos(std::clamp(std::abs(vec1.dot(vec2)) / denom, -1.0, 1.0)) < param.growAng)
			{
				//double score = 0.0;
				cv::Point3d p1(0, 0, 0);
				cv::Point3d p2(0, 0, 0);
				double score = nlopt_vecRefine3(imgInfo, spaceRec, revRow, vec2, param, "par", p1, p2);
				if (score > maxscore)
				{
					maxscore = score;
					mp1 = p1;
					mp2 = p2;
				}
			}
		}

		if (maxscore > 0) {
			float* dst = reviseRes.ptr<float>(revRow);
			dst[0] = static_cast<float>(maxscore);
			dst[1] = static_cast<float>(mp1.x);
			dst[2] = static_cast<float>(mp1.y);
			dst[3] = static_cast<float>(mp1.z);
			dst[4] = static_cast<float>(mp2.x);
			dst[5] = static_cast<float>(mp2.y);
			dst[6] = static_cast<float>(mp2.z);
		}
	}
	return reviseRes;
}

cv::Mat lineGrow2(const IMG_INFO& imgInfo, const SPACE_REC& spaceRec, const cv::Mat& revised3D, const cv::Mat& reviseID, PARAMS param) {
	if (revised3D.empty() || reviseID.empty()) return cv::Mat::zeros(spaceRec.lines3D.rows, 7, CV_32FC1);
	cv::Mat reviseline;
	cv::Mat baseline = revised3D;
	for (int i = 0; i < reviseID.rows; i++) {
		reviseline.push_back(spaceRec.lines3D.row(reviseID.at<float>(i, 0)));
	}

	cv::Mat searchMat = (baseline.colRange(0, 3) + baseline.colRange(3, 6)) / 2;
	cv::Mat queriesMat = (reviseline.colRange(0, 3) + reviseline.colRange(3, 6)) / 2;

	cv::Mat vecDist, vecIndx;
	cv::flann::KDTreeIndexParams  indexParams(6);
	

	cv::flann::SearchParams knn_params(64);
	safeLineKnn(searchMat, queriesMat, vecIndx, vecDist, 20);
	std::atomic<int> count{ 0 };
	double threshold = 3.141592653589793 / 2 - param.growAng;

	cv::Mat reviseRes = cv::Mat::zeros(spaceRec.lines3D.rows, 7, CV_32FC1);
#pragma omp parallel for schedule(dynamic, 1)
	for (int i = 0; i < reviseID.rows; i++) {
		const int revRow = static_cast<int>(reviseID.at<float>(i, 0));
		cv::Mat l3d1 = spaceRec.lines3D.row(revRow);
		cv::Mat vec1 = l3d1.colRange(0, 3) - l3d1.colRange(3, 6);
		double maxscore = 0;
		cv::Point3d mp1, mp2;
		for (int j = 0; j < vecIndx.cols; j++) {
			int idbase = vecIndx.at<int>(i, j);
			cv::Mat planeVec = baseline.row(idbase).colRange(6, baseline.cols);
			const double denom = cv::norm(vec1) * cv::norm(planeVec);
			if (denom <= 0.0) continue;
			if (std::acos(std::clamp(std::abs(vec1.dot(planeVec)) / denom, -1.0, 1.0)) > threshold) {
				//double score = 0.0;
				cv::Point3d p1(0, 0, 0);
				cv::Point3d p2(0, 0, 0);
				double score = nlopt_vecRefine3(imgInfo, spaceRec, revRow, planeVec, param, "var", p1, p2);
				if (score > maxscore) {
					maxscore = score;
					mp1 = p1;
					mp2 = p2;
				}
			}
		}

		if (maxscore == 0) continue;
		++count;
		float* dst = reviseRes.ptr<float>(revRow);
		dst[0] = static_cast<float>(maxscore);
		dst[1] = static_cast<float>(mp1.x);
		dst[2] = static_cast<float>(mp1.y);
		dst[3] = static_cast<float>(mp1.z);
		dst[4] = static_cast<float>(mp2.x);
		dst[5] = static_cast<float>(mp2.y);
		dst[6] = static_cast<float>(mp2.z);
	}
	std::cout << "lineGrow2  " << count.load() << std::endl;
	return reviseRes;
}

cv::Mat extractMaxLine(const cv::Mat& line1, const cv::Mat& line2) {
	cv::Mat lineRef;
	cv::Mat	oneLine = cv::Mat(1, line1.cols, CV_32FC1);
	int cc = 0;
	for (int i = 0; i < line1.rows; i++) {
		double vs = 0;
		int id = -1;
		if (line1.at<float>(i, 0) > line2.at<float>(i, 0)) {
			id = 0;
			vs = line1.at<float>(i, 0);
		}
		else {
			id = 1;
			vs = line2.at<float>(i, 0);
		}

		if (vs == 0) continue;

		if (id == 0) {
			line1.row(i).colRange(1, line1.cols).copyTo(oneLine.row(0).colRange(1, line1.cols));
			oneLine.at<float>(0, 0) = i;

			lineRef.push_back(oneLine.row(0));
		}
		if (id == 1) {
			line2.row(i).colRange(1, line2.cols).copyTo(oneLine.row(0).colRange(1, line2.cols));
			oneLine.at<float>(0, 0) = i;
			lineRef.push_back(oneLine.row(0));
		}
	}

	return lineRef;
}

inline bool medianPtFast(const std::vector<cv::Vec3d>& O1, const std::vector<cv::Vec3d>& O2, const cv::Vec3d& p1, const cv::Vec3d& p2, float* out6) {
	if (O1.empty() || O2.empty()) return false;
	const cv::Vec3d dir = p2 - p1;
	const double dirLen = cv::norm(dir);
	if (!(dirLen > 1e-12) || !std::isfinite(dirLen)) return false;
	const cv::Vec3d u = dir * (1.0 / dirLen);

	std::vector<double> t1s, t2s;
	t1s.reserve(O1.size());
	t2s.reserve(O2.size());
	for (const auto& pt : O1) t1s.push_back((pt - p1).dot(u));
	for (const auto& pt : O2) t2s.push_back((pt - p1).dot(u));

	const double med1 = median(t1s);
	const double med2 = median(t2s);
	if (!std::isfinite(med1) || !std::isfinite(med2) || std::abs(med2 - med1) <= 1e-6)
		return false;

	const cv::Vec3d outSt = p1 + med1 * u;
	const cv::Vec3d outEd = p1 + med2 * u;
	for (int k = 0; k < 3; ++k) {
		if (!std::isfinite(outSt[k]) || !std::isfinite(outEd[k])) return false;
		out6[k] = static_cast<float>(outSt[k]);
		out6[3 + k] = static_cast<float>(outEd[k]);
	}
	const double dx = static_cast<double>(out6[0]) - out6[3];
	const double dy = static_cast<double>(out6[1]) - out6[4];
	const double dz = static_cast<double>(out6[2]) - out6[5];
	return (dx * dx + dy * dy + dz * dz) > 0.0;
}

inline bool reconstructLineFast(const float* line3d, const IMG_INFO& imgInfo,
	const std::vector<cv::Matx33f>& camInvs, const std::vector<cv::Vec3d>& camCenters,
	const float* camPtr, const float* linePtr, const float* cluPtr, int counters,
	double maxRayLineDist, float* out6, std::vector<cv::Vec3d>& O1, std::vector<cv::Vec3d>& O2) {
	const int numCams = static_cast<int>(camCenters.size());
	const int cam0 = static_cast<int>(camPtr[0]);
	const int cam1 = static_cast<int>(camPtr[1]);
	if (cam0 < 0 || cam0 >= numCams || cam1 < 0 || cam1 >= numCams ||
		cam0 >= static_cast<int>(imgInfo.cameras.size()) || cam1 >= static_cast<int>(imgInfo.cameras.size()))
		return false;
	const cv::Vec3d& cen0 = camCenters[cam0];
	const cv::Vec3d r1(static_cast<double>(line3d[0]) - cen0[0], static_cast<double>(line3d[1]) - cen0[1], static_cast<double>(line3d[2]) - cen0[2]);
	const cv::Vec3d r2(static_cast<double>(line3d[3]) - cen0[0], static_cast<double>(line3d[4]) - cen0[1], static_cast<double>(line3d[5]) - cen0[2]);
	const double d1 = cv::norm(r1);
	const double d2 = cv::norm(r2);
	if (!(d1 > 0.0) || !(d2 > 0.0) || !std::isfinite(d1) || !std::isfinite(d2))
		return false;
	const cv::Vec3d p1 = cen0 + r1;
	const cv::Vec3d p2 = cen0 + r2;
	const cv::Vec3d pDir = p2 - p1;
	const double origLen = cv::norm(pDir);
	if (!(origLen > 1e-9) || !std::isfinite(origLen))
		return false;

	O1.clear();
	O2.clear();
	int cc = 0;
	for (int i = 0; i < counters; ++i) {
		if (cluPtr[i] == 0) continue;
		const int cid = static_cast<int>(camPtr[i]);
		if (cid < 0 || cid >= numCams || cid >= static_cast<int>(imgInfo.cameras.size())) continue;
		const int lid = static_cast<int>(linePtr[i]);
		if (lid < 0 || lid >= imgInfo.lines[cid].rows) continue;
		const cv::Vec3d& ceni = camCenters[cid];
		const float* lp = imgInfo.lines[cid].ptr<float>(lid);
		const cv::Vec3f r1f = camInvs[cid] * cv::Vec3f(lp[0], lp[1], 1.0f);
		const cv::Vec3f r2f = camInvs[cid] * cv::Vec3f(lp[2], lp[3], 1.0f);
		const cv::Vec3d ray1(r1f[0], r1f[1], r1f[2]);
		const cv::Vec3d ray2(r2f[0], r2f[1], r2f[2]);

		cv::Vec3d oo1, oo2;
		double dist = 0.0;
		if (sinAngleVecs(pDir, ray1) >= LINE_RAY_SIN_MIN) {
			line2lineDistFast(p1, p2, ceni, ceni + ray1, oo1, oo2, dist);
			if (std::isfinite(dist) && dist <= maxRayLineDist &&
				std::isfinite(oo1[0]) && std::isfinite(oo1[1]) && std::isfinite(oo1[2]) &&
				cameraDepth(imgInfo.cameras[cid], oo1) > 1e-3 &&
				cameraDepth(imgInfo.cameras[cid], oo2) > 1e-3) {
				O1.push_back(oo1);
			}
		}
		if (sinAngleVecs(pDir, ray2) >= LINE_RAY_SIN_MIN) {
			line2lineDistFast(p1, p2, ceni, ceni + ray2, oo1, oo2, dist);
			if (std::isfinite(dist) && dist <= maxRayLineDist &&
				std::isfinite(oo1[0]) && std::isfinite(oo1[1]) && std::isfinite(oo1[2]) &&
				cameraDepth(imgInfo.cameras[cid], oo1) > 1e-3 &&
				cameraDepth(imgInfo.cameras[cid], oo2) > 1e-3) {
				O2.push_back(oo1);
			}
		}
		++cc;
	}

	if (cc == 0 || O1.empty() || O2.empty()) return false;
	if (!medianPtFast(O1, O2, p1, p2, out6)) return false;

	const cv::Vec3d outSt(out6[0], out6[1], out6[2]);
	const cv::Vec3d outEd(out6[3], out6[4], out6[5]);
	if (cameraDepth(imgInfo.cameras[cam0], outSt) <= 1e-3 ||
		cameraDepth(imgInfo.cameras[cam0], outEd) <= 1e-3 ||
		cameraDepth(imgInfo.cameras[cam1], outSt) <= 1e-3 ||
		cameraDepth(imgInfo.cameras[cam1], outEd) <= 1e-3)
		return false;
	const double newLen = cv::norm(outEd - outSt);
	if (!(newLen > 1e-6) || !std::isfinite(newLen) || newLen > 3.0 * origLen)
		return false;
	return true;
}

cv::Mat multiReconstruction(cv::Mat lines3D, const IMG_INFO& imgInfo, const SPACE_REC& spaceRec, PARAMS param) {
	if (lines3D.empty() || lines3D.rows < 2) return lines3D;
	cv::Mat midp = (lines3D.colRange(1, 4) + lines3D.colRange(4, 7)) / 2;
	cv::Mat vecs = lines3D.colRange(1, 4) - lines3D.colRange(4, 7);

	cv::Mat vecDist, vecIndx;
	safeLineKnn(midp, midp, vecIndx, vecDist, int(param.colinearNum)+1);

	const int numCams = static_cast<int>(imgInfo.cameras.size());
	std::vector<cv::Matx33f> camInvs(numCams);
	std::vector<cv::Vec3d> camCenters(numCams);
	for (int c = 0; c < numCams; ++c) {
		cv::Mat invA;
		cv::invert(imgInfo.cameras[c].rowRange(0, 3).colRange(0, 3), invA, cv::DECOMP_SVD);
		for (int r = 0; r < 3; ++r)
			for (int k = 0; k < 3; ++k)
				camInvs[c](r, k) = invA.at<float>(r, k);
		const cv::Mat& cen = imgInfo.centers[c];
		camCenters[c] = cv::Vec3d(cen.at<float>(0, 0), cen.at<float>(0, 1), cen.at<float>(0, 2));
	}

	const double maxRayLineDist = param.dist3D > 0.0 ? std::max(1.0, 6.0 * param.dist3D) : 5.0;
	const int nRows = lines3D.rows;
#pragma omp parallel for schedule(dynamic, 1)
	for (int i = 0; i < nRows; i++) {
		const float* v1 = vecs.ptr<float>(i);
		const double n1 = std::sqrt(static_cast<double>(v1[0]) * v1[0] + static_cast<double>(v1[1]) * v1[1] + static_cast<double>(v1[2]) * v1[2]);
		if (!(n1 > 0.0)) continue;

		const int* knnRow = vecIndx.ptr<int>(i);
		int cc = 0, checked = 0;
		for (int j = 0; j < vecIndx.cols && checked < int(param.colinearNum); ++j) {
			const int id2 = knnRow[j];
			if (id2 == i) continue;
			++checked;
			const float* v2 = vecs.ptr<float>(id2);
			const double n2 = std::sqrt(static_cast<double>(v2[0]) * v2[0] + static_cast<double>(v2[1]) * v2[1] + static_cast<double>(v2[2]) * v2[2]);
			const double denom = n1 * n2;
			if (denom <= 0.0) continue;
			const double dotVal = std::abs(static_cast<double>(v1[0]) * v2[0] + static_cast<double>(v1[1]) * v2[1] + static_cast<double>(v1[2]) * v2[2]);
			if (std::acos(std::clamp(dotVal / denom, -1.0, 1.0)) > param.maxAng) continue;
			cc++;
		}
		if (cc < param.longLineNum) continue;

		float* dstRow = lines3D.ptr<float>(i);
		const int id1 = static_cast<int>(dstRow[0]);
		if (id1 < 0 || id1 >= spaceRec.counters.rows) continue;
		float out6[6];
		std::vector<cv::Vec3d> O1, O2;
		if (reconstructLineFast(dstRow + 1, imgInfo, camInvs, camCenters,
			spaceRec.camid.ptr<float>(id1), spaceRec.lineid.ptr<float>(id1), spaceRec.clusters.ptr<float>(id1),
			static_cast<int>(spaceRec.counters.at<float>(id1, 0)), maxRayLineDist, out6, O1, O2)) {
			for (int k = 0; k < 6; ++k) dstRow[1 + k] = out6[k];
		}
	}
	return lines3D;
}

void lineCluster(SfMManager* sfm, MergeProcess* mergeProc) {
	IMG_INFO imgInfo;
	SFM_INFO sfmInfo;
	ARR_INFO arrInfo;
	SPACE_REC spaceRec;
	PARAMS param;

	imgInfo.cameras.resize(sfm->camsNumber());
	imgInfo.centers.resize(sfm->camsNumber());
	imgInfo.lines.resize(sfm->camsNumber());
	for (int i = 0; i < sfm->camsNumber(); i++) {
		imgInfo.cameras[i] = sfm->iCameraMat(i);
		imgInfo.centers[i] = sfm->iCameraCenter(i);
		imgInfo.lines[i] = sfm->getImageLines(i);
	}

    if (std::none_of(mergeProc->camsID.begin(), mergeProc->camsID.end(), [](const auto& group){ return !group.empty(); })) {
        exportLineResults(sfm->outFolder, cv::Mat(), spaceRec, imgInfo.lines, *sfm->allImageNames());
        return;
    }
	size_t maxCounters = 0;
	size_t zeroCount = 0;
	for (int i = 0; i < mergeProc->camsID.size(); i++) {
		if (mergeProc->camsID[i].size() == 0) {
			zeroCount++;
			continue;
		}
		for (int j = 0; j < mergeProc->camsID[i].size(); j++) {
			if (mergeProc->camsID[i][j].size() > maxCounters) {
				maxCounters = mergeProc->camsID[i][j].size();
			}
		}
	}

	sfmInfo.camID.resize(mergeProc->camsID.size() - zeroCount);
	sfmInfo.lineID.resize(mergeProc->camsID.size() - zeroCount);
	sfmInfo.counters.resize(mergeProc->camsID.size() - zeroCount);
	sfmInfo.pairID = cv::Mat::zeros(mergeProc->camsID.size() - zeroCount, 2, CV_32FC1);

	int indx = 0;
	for (int i = 0; i < mergeProc->camsID.size(); i++) {
		if (mergeProc->camsID[i].size() == 0) continue;
		sfmInfo.counters[indx] = cv::Mat::zeros(mergeProc->camsID[i].size(), 1, CV_32FC1);
		sfmInfo.camID[indx] = cv::Mat::zeros(mergeProc->camsID[i].size(), maxCounters, CV_32FC1);
		sfmInfo.lineID[indx] = cv::Mat::zeros(mergeProc->camsID[i].size(), maxCounters, CV_32FC1);
		for (int j = 0; j < mergeProc->camsID[i].size(); j++) {
			sfmInfo.counters[indx].at<float>(j, 0) = mergeProc->camsID[i][j].size();
			for (int k = 0; k < mergeProc->camsID[i][j].size(); k++) {
				sfmInfo.camID[indx].at<float>(j, k) = mergeProc->camsID[i][j][k];
				sfmInfo.lineID[indx].at<float>(j, k) = mergeProc->lineID[i][j][k];
			}
		}
		sfmInfo.pairID.at<float>(indx, 0) = sfmInfo.camID[indx].at<float>(0, 0) + 1;
		sfmInfo.pairID.at<float>(indx, 1) = sfmInfo.camID[indx].at<float>(0, 1) + 1;
		indx++;
	}
	// The sweep results have been copied into sfmInfo and are no longer used.
	std::vector<std::vector<std::vector<int>>>().swap(mergeProc->camsID);
	std::vector<std::vector<std::vector<int>>>().swap(mergeProc->lineID);

	// Satge 2: normBuild
	normalBuild(sfm->multiPoints, sfmInfo, imgInfo, arrInfo);
	std::vector<cv::Mat>().swap(sfm->multiPoints);

	// Satge 3: cluster
	callAdaptiveLineCluster(sfmInfo, imgInfo, arrInfo, spaceRec);
	std::vector<cv::Mat>().swap(sfmInfo.camID);
	std::vector<cv::Mat>().swap(sfmInfo.lineID);
	std::vector<cv::Mat>().swap(sfmInfo.counters);
	sfmInfo.pairID.release();

	param.dist3D = arrInfo.distmean;

	if (spaceRec.lines3D.empty()) {
        exportLineResults(sfm->outFolder, cv::Mat(), spaceRec, imgInfo.lines, *sfm->allImageNames());
        return;
    }
	// Satge 4: colinear refine
	cv::Mat colinearRef = colinearRefine(imgInfo, spaceRec, param);

	// Satge 5: coplanar refine
	cv::Mat planeRef = coplanarRef(imgInfo, spaceRec, param);

	cv::Mat control3D, reviseID;

	// Satge space line
	divideSpaceLine(control3D, reviseID, colinearRef, planeRef);

	// Satge line grow
	cv::Mat revised3D2 = lineGrow1(imgInfo, spaceRec, control3D, reviseID, param);

	cv::Mat planeids;
	for (int i = 0; i < planeRef.rows; i++) {
		if (planeRef.at<float>(i, 0) > 0) {
			planeids.push_back(planeRef.row(i).colRange(1, planeRef.cols));
		}
	}
	// Satge 8
	cv::Mat revised3D3 = lineGrow2(imgInfo, spaceRec, planeids, reviseID, param);

	// Satge 9
	cv::Mat lineref = extractMaxLine(revised3D2, revised3D3);

	cv::Mat in;
	if (!control3D.empty() && !lineref.empty()) {
		cv::vconcat(control3D, lineref, in);
	}
	else if (!control3D.empty()) {
		in = control3D;
	}
	else {
		in = lineref;
	}

	// Satge 10
	cv::Mat lines3D = multiReconstruction(in, imgInfo, spaceRec, param);

	// Final geometric sanity filter (cheirality, non-grazing ray angle, >=3 independent planes,
	// visibility ratio, scale-invariant SfM bounds, 2D reprojection consistency, adaptive 3D SfM surface support,
	// and collinear low-support rejection).
	cv::Mat filteredLines3D;
	if (!lines3D.empty()) {
		bool hasBounds = false;
		double minX = 0.0, maxX = 0.0, minY = 0.0, maxY = 0.0, minZ = 0.0, maxZ = 0.0;
		double medSfmZ = 0.0;
		bool hasMedSfmZ = false;
		const cv::Mat& sfmPts = sfm->points3DMat();
		if (!sfmPts.empty() && sfmPts.rows >= 10 && sfmPts.cols >= 3 && sfmPts.type() == CV_32FC1) {
			std::vector<double> xs, ys, zs;
			xs.reserve(sfmPts.rows);
			ys.reserve(sfmPts.rows);
			zs.reserve(sfmPts.rows);
			for (int r = 0; r < sfmPts.rows; ++r) {
				const float* p = sfmPts.ptr<float>(r);
				if (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2])) {
					xs.push_back(static_cast<double>(p[0]));
					ys.push_back(static_cast<double>(p[1]));
					zs.push_back(static_cast<double>(p[2]));
				}
			}
			hasBounds = computeScaleInvariantBounds(xs, ys, zs, minX, maxX, minY, maxY, minZ, maxZ);
			if (!zs.empty()) {
				const size_t midZIdx = zs.size() / 2;
				std::nth_element(zs.begin(), zs.begin() + midZIdx, zs.end());
				medSfmZ = zs[midZIdx];
				hasMedSfmZ = std::isfinite(medSfmZ);
			}
		}

		const int numCams = static_cast<int>(imgInfo.cameras.size());
		std::vector<int> imW(numCams, 0), imH(numCams, 0);
		std::vector<const float*> camPtrs(numCams, nullptr);
		std::vector<double> camFocalAlpha(numCams, 1.0);
		std::vector<cv::Vec3d> camOptAxis(numCams, cv::Vec3d(0.0, 0.0, 0.0));
		std::vector<cv::Vec3d> allCamCenters;
		std::vector<double> allCamZs;
		allCamCenters.reserve(numCams);
		allCamZs.reserve(numCams);
		double sumAbsOptZ = 0.0;
		for (int c = 0; c < numCams; ++c) {
			sfm->iImSize(c, imH[c], imW[c]);
			camPtrs[c] = imgInfo.cameras[c].ptr<float>();
			camFocalAlpha[c] = computeFocalDepthScale(camPtrs[c]);
			camOptAxis[c] = computeCameraOpticalAxis(camPtrs[c]);
			sumAbsOptZ += std::abs(camOptAxis[c][2]);
			const cv::Mat& cen = imgInfo.centers[c];
			const double cz = static_cast<double>(cen.at<float>(0, 2));
			allCamCenters.emplace_back(cen.at<float>(0, 0), cen.at<float>(0, 1), cz);
			if (std::isfinite(cz)) allCamZs.push_back(cz);
		}
		const double medCamStep = computeMedianCamStep(allCamCenters);
		double medCamAlt = 0.0;
		if (hasMedSfmZ && !allCamZs.empty() && numCams > 0 && (sumAbsOptZ / static_cast<double>(numCams)) > 0.4) {
			const size_t midCamZIdx = allCamZs.size() / 2;
			std::nth_element(allCamZs.begin(), allCamZs.begin() + midCamZIdx, allCamZs.end());
			const double alt = allCamZs[midCamZIdx] - medSfmZ;
			if (std::isfinite(alt) && alt > 1e-3) medCamAlt = alt;
		}

		const int nRows = lines3D.rows;
		const double minMidRaySin = std::sin(3.0 * CV_PI / 180.0);
		std::vector<uint8_t> keepFlags(nRows, 0);
		std::vector<int> rowValidObs(nRows, 0);
		std::vector<int> rowNVis(nRows, 0);
		std::vector<double> rowVisRatio(nRows, 1.0);
		std::vector<double> rowCamPerp(nRows, 1e9);
		std::vector<double> rowMedReproj(nRows, 99.0);
		std::vector<double> rowAbsVertSin(nRows, 0.0);
		std::atomic<std::size_t> dropCheirality{ 0 }, dropGrazing{ 0 }, dropCoplanar{ 0 },
			dropBounds{ 0 }, dropGeom{ 0 }, dropVisibility{ 0 }, dropReproj{ 0 }, dropDepthPlane{ 0 };

#pragma omp parallel for schedule(dynamic, 256)
		for (int r = 0; r < nRows; ++r) {
			const float* row = lines3D.ptr<float>(r);
			const int track = static_cast<int>(row[0]);
			if (track < 0 || track >= spaceRec.counters.rows) { ++dropGeom; continue; }
			const cv::Vec3d P1(row[1], row[2], row[3]);
			const cv::Vec3d P2(row[4], row[5], row[6]);
			if (!std::isfinite(P1[0]) || !std::isfinite(P1[1]) || !std::isfinite(P1[2]) ||
				!std::isfinite(P2[0]) || !std::isfinite(P2[1]) || !std::isfinite(P2[2])) {
				++dropGeom; continue;
			}
			const cv::Vec3d dir = P2 - P1;
			const double dirNorm = cv::norm(dir);
			if (!(dirNorm > 1e-6)) { ++dropGeom; continue; }
			const double absVertSin = std::abs(dir[2]) / dirNorm;

			if (hasBounds) {
				if (P1[0] < minX || P1[0] > maxX || P1[1] < minY || P1[1] > maxY || P1[2] < minZ || P1[2] > maxZ ||
					P2[0] < minX || P2[0] > maxX || P2[1] < minY || P2[1] > maxY || P2[2] < minZ || P2[2] > maxZ) {
					++dropBounds; continue;
				}
			}

			const int cnt = static_cast<int>(spaceRec.counters.at<float>(track, 0));
			if (cnt < 3) { ++dropCheirality; continue; }
			const float* cluPtr = spaceRec.clusters.ptr<float>(track);
			const float* camPtr = spaceRec.camid.ptr<float>(track);
			const float* linePtr = spaceRec.lineid.ptr<float>(track);
			if (cluPtr[0] == 0.0f || cluPtr[1] == 0.0f) { ++dropCheirality; continue; }

			const int c0 = static_cast<int>(camPtr[0]);
			const int c1 = static_cast<int>(camPtr[1]);
			if (c0 < 0 || c0 >= numCams || c1 < 0 || c1 >= numCams ||
				cameraDepth(camPtrs[c0], P1) <= 1e-3 ||
				cameraDepth(camPtrs[c0], P2) <= 1e-3 ||
				cameraDepth(camPtrs[c1], P1) <= 1e-3 ||
				cameraDepth(camPtrs[c1], P2) <= 1e-3) {
				++dropCheirality; continue;
			}

			const cv::Vec3d mid = 0.5 * (P1 + P2);
			double maxObsDepth = std::max(cameraDepth(camPtrs[c0], mid), cameraDepth(camPtrs[c1], mid));
			std::vector<cv::Vec3d> validSupportCenters;
			std::vector<int> validSlots;
			validSupportCenters.reserve(std::max(0, cnt - 2));
			validSlots.reserve(cnt);
			validSlots.push_back(0);
			validSlots.push_back(1);
			for (int k = 2; k < cnt; ++k) {
				if (cluPtr[k] == 0.0f) continue;
				const int ck = static_cast<int>(camPtr[k]);
				if (ck < 0 || ck >= numCams) continue;
				if (cameraDepth(camPtrs[ck], P1) > 1e-3 &&
					cameraDepth(camPtrs[ck], P2) > 1e-3) {
					const cv::Mat& cenk = imgInfo.centers[ck];
					validSupportCenters.emplace_back(cenk.at<float>(0, 0), cenk.at<float>(0, 1), cenk.at<float>(0, 2));
					validSlots.push_back(k);
					maxObsDepth = std::max(maxObsDepth, cameraDepth(camPtrs[ck], mid));
				}
			}
			if (validSupportCenters.empty()) { ++dropCheirality; continue; }

			const cv::Mat& cen0Mat = imgInfo.centers[c0];
			const cv::Mat& cen1Mat = imgInfo.centers[c1];
			const cv::Vec3d C0(cen0Mat.at<float>(0, 0), cen0Mat.at<float>(0, 1), cen0Mat.at<float>(0, 2));
			const cv::Vec3d C1(cen1Mat.at<float>(0, 0), cen1Mat.at<float>(0, 1), cen1Mat.at<float>(0, 2));
			const double sin0 = sinAngleVecs(dir, P1 - C0);
			const double sin1 = sinAngleVecs(dir, P2 - C0);
			if (sinAngleVecs(dir, mid - C0) < minMidRaySin || std::max(sin0, sin1) < LINE_RAY_SIN_MIN) {
				++dropGrazing; continue;
			}

			double maxPlanePairSin = 0.0;
			const int planeTier = planeSupportTier(P1, P2, C0, C1, validSupportCenters, LINE_MIN_THIRD_PLANE_SIN, 0.121869, &maxPlanePairSin);
			if (planeTier == 0) {
				++dropCoplanar; continue;
			}

			std::vector<cv::Vec3d> allValidCenters;
			allValidCenters.reserve(2 + validSupportCenters.size());
			allValidCenters.push_back(C0);
			allValidCenters.push_back(C1);
			allValidCenters.insert(allValidCenters.end(), validSupportCenters.begin(), validSupportCenters.end());

			// View-direction-aware visibility check (excludes blind/back-facing oblique & nadir cameras).
			std::vector<cv::Vec3d> obsAxes;
			obsAxes.reserve(validSlots.size());
			for (int slot : validSlots) {
				const int ck = static_cast<int>(camPtr[slot]);
				if (ck >= 0 && ck < numCams) obsAxes.push_back(camOptAxis[ck]);
			}

			const double maxVisDepth = 1.15 * maxObsDepth;
			int nVis = 0;
			int nVisAll = 0;
			bool allVisNearNadir = true;
			for (int c = 0; c < numCams; ++c) {
				if (imW[c] <= 0 || imH[c] <= 0) continue;
				const float* P = camPtrs[c];
				const double z = static_cast<double>(P[8]) * mid[0] + static_cast<double>(P[9]) * mid[1] + static_cast<double>(P[10]) * mid[2] + static_cast<double>(P[11]);
				if (!(z > 1e-2) || z > maxVisDepth || !std::isfinite(z)) continue;
				const double invZ = 1.0 / z;
				const double u = (static_cast<double>(P[0]) * mid[0] + static_cast<double>(P[1]) * mid[1] + static_cast<double>(P[2]) * mid[2] + static_cast<double>(P[3])) * invZ;
				const double v = (static_cast<double>(P[4]) * mid[0] + static_cast<double>(P[5]) * mid[1] + static_cast<double>(P[6]) * mid[2] + static_cast<double>(P[7])) * invZ;
				if (u >= 0.0 && u < static_cast<double>(imW[c]) && v >= 0.0 && v < static_cast<double>(imH[c])) {
					++nVisAll;
					if (std::abs(camOptAxis[c][2]) < 0.90)
						allVisNearNadir = false;
					if (isViewDirectionCompatible(camOptAxis[c], obsAxes, 0.819152))
						++nVis;
				}
			}
			if (shouldRejectTwoPlaneInterior(planeTier, allVisNearNadir, nVis, nVisAll)) {
				++dropCoplanar; continue;
			}
			const int nValidObs = 2 + static_cast<int>(validSupportCenters.size());
			const double visRatio = static_cast<double>(nValidObs) / static_cast<double>(std::max(1, nVis));
			if (nVis >= 8 && (visRatio < 0.08 || (nValidObs <= 4 && visRatio < 0.12))) {
				++dropVisibility; continue;
			}

			// 2D reprojection consistency check across valid selected observations.
			std::vector<double> reprojErrs;
			reprojErrs.reserve(validSlots.size());
			int inlierViews = 0;
			for (int slot : validSlots) {
				const int ck = static_cast<int>(camPtr[slot]);
				const int lid = static_cast<int>(linePtr[slot]);
				if (ck < 0 || ck >= numCams || lid < 0 || lid >= imgInfo.lines[ck].rows || imgInfo.lines[ck].cols < 4)
					continue;
				const double err = computeLineReprojErrorPx(camPtrs[ck], P1, P2, imgInfo.lines[ck].ptr<float>(lid));
				if (std::isfinite(err)) {
					reprojErrs.push_back(err);
					if (err <= 3.5) ++inlierViews;
				}
			}
			if (reprojErrs.size() < 3 || inlierViews < 3) {
				++dropReproj; continue;
			}
			const size_t midErrIdx = reprojErrs.size() / 2;
			std::nth_element(reprojErrs.begin(), reprojErrs.begin() + midErrIdx, reprojErrs.end());
			const double medReproj = reprojErrs[midErrIdx];
			if (medReproj > 3.0) {
				++dropReproj; continue;
			}

			// Exempt steep/vertical facade lines (pitch >= 45 deg) from 2D smooth-surface depth_plane rejection.
			if (absVertSin < 0.707107) {
				std::vector<double> depthSres;
				std::vector<double> depthZscores;
				double alphaSum = 0.0;
				depthSres.reserve(validSlots.size());
				depthZscores.reserve(validSlots.size());
				for (int slot : validSlots) {
					const int ck = static_cast<int>(camPtr[slot]);
					const int lid = static_cast<int>(linePtr[slot]);
					if (ck < 0 || ck >= numCams || lid < 0 || lid >= imgInfo.lines[ck].rows || imgInfo.lines[ck].cols < 14)
						continue;
					const float* l2d = imgInfo.lines[ck].ptr<float>(lid);
					const double wHat = static_cast<double>(l2d[11]);
					const double pMad = static_cast<double>(l2d[12]);
					const float isSmooth = l2d[13];
					if (isSmooth > 0.5f && std::isfinite(wHat) && wHat > 1e-3 && std::isfinite(pMad) && pMad >= 0.0) {
						const double wLine = computeSegmentDepthAt2DPoint(camPtrs[ck], P1, P2, l2d[4], l2d[5]);
						if (std::isfinite(wLine) && wLine > 1e-3) {
							depthSres.push_back((wLine - wHat) / wHat);
							depthZscores.push_back(std::abs(wLine - wHat) / std::max(pMad, 0.002 * camFocalAlpha[ck] * wHat));
							alphaSum += camFocalAlpha[ck];
						}
					}
				}
				const double meanAlpha = depthSres.empty() ? 1.0 : (alphaSum / static_cast<double>(depthSres.size()));
				if (shouldDropByMultiViewDepthPlane(depthSres, depthZscores, nValidObs, meanAlpha)) {
					++dropDepthPlane; continue;
				}
			}

			rowValidObs[r] = nValidObs;
			rowNVis[r] = nVis;
			rowVisRatio[r] = visRatio;
			rowMedReproj[r] = medReproj;
			rowAbsVertSin[r] = absVertSin;
			rowCamPerp[r] = computeMaxPerpFromAxis(allValidCenters);
			keepFlags[r] = 1;
		}

		// Pass 2: batch 3D SfM surface support & collinear low-support rejection (outside OpenMP).
		std::vector<int> pass1Rows;
		pass1Rows.reserve(nRows);
		for (int r = 0; r < nRows; ++r) {
			if (keepFlags[r]) pass1Rows.push_back(r);
		}

		std::size_t dropSfmSupport = 0;
		std::size_t dropHoriz3D = 0;
		std::size_t dropCollinear = 0;
		double p50SfmDist = 0.0;
		bool hasSfmDist = false;
		std::vector<double> rowDmin(pass1Rows.size(), 0.0);
		std::vector<double> rowDmed(pass1Rows.size(), 0.0);

		if (!sfmPts.empty() && sfmPts.rows >= 100 && sfmPts.cols >= 3 && sfmPts.type() == CV_32FC1 && !pass1Rows.empty()) {
			const int stride = std::max(1, sfmPts.rows / 1000000);
			std::vector<cv::Vec3f> sampleVec;
			sampleVec.reserve((sfmPts.rows + stride - 1) / stride);
			for (int i = 0; i < sfmPts.rows; i += stride) {
				const float* p = sfmPts.ptr<float>(i);
				if (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2])) {
					sampleVec.emplace_back(p[0], p[1], p[2]);
				}
			}
			if (sampleVec.size() >= 100) {
				cv::Mat sfmSample(static_cast<int>(sampleVec.size()), 3, CV_32FC1, sampleVec.data());
				cv::Mat queryPts(static_cast<int>(pass1Rows.size()) * 3, 3, CV_32FC1);
				for (size_t idx = 0; idx < pass1Rows.size(); ++idx) {
					const float* row = lines3D.ptr<float>(pass1Rows[idx]);
					float* q0 = queryPts.ptr<float>(static_cast<int>(idx * 3 + 0));
					float* q1 = queryPts.ptr<float>(static_cast<int>(idx * 3 + 1));
					float* q2 = queryPts.ptr<float>(static_cast<int>(idx * 3 + 2));
					q0[0] = row[1]; q0[1] = row[2]; q0[2] = row[3];
					q1[0] = 0.5f * (row[1] + row[4]); q1[1] = 0.5f * (row[2] + row[5]); q1[2] = 0.5f * (row[3] + row[6]);
					q2[0] = row[4]; q2[1] = row[5]; q2[2] = row[6];
				}
				cv::Mat nnIds, nnSqDists;
				safeLineKnn(sfmSample, queryPts, nnIds, nnSqDists, 1);
				if (!nnSqDists.empty() && nnSqDists.rows == queryPts.rows) {
					std::vector<double> allDmed;
					allDmed.reserve(pass1Rows.size());
					for (size_t idx = 0; idx < pass1Rows.size(); ++idx) {
						double ds[3] = {
							std::sqrt(std::max(0.0f, nnSqDists.at<float>(static_cast<int>(idx * 3 + 0), 0))),
							std::sqrt(std::max(0.0f, nnSqDists.at<float>(static_cast<int>(idx * 3 + 1), 0))),
							std::sqrt(std::max(0.0f, nnSqDists.at<float>(static_cast<int>(idx * 3 + 2), 0)))
						};
						std::sort(ds, ds + 3);
						rowDmin[idx] = ds[0];
						rowDmed[idx] = ds[1];
						if (std::isfinite(ds[1])) allDmed.push_back(ds[1]);
					}
					if (!allDmed.empty()) {
						const size_t midIdx = allDmed.size() / 2;
						std::nth_element(allDmed.begin(), allDmed.begin() + midIdx, allDmed.end());
						p50SfmDist = allDmed[midIdx];
						if (std::isfinite(p50SfmDist) && p50SfmDist > 1e-6) {
							hasSfmDist = true;
							for (size_t idx = 0; idx < pass1Rows.size(); ++idx) {
								const int r = pass1Rows[idx];
								const bool isNonCollinear = (medCamStep > 1e-6) && (rowCamPerp[r] >= 0.25 * medCamStep);
								if (shouldDropBySfmSupport(rowDmin[idx], rowDmed[idx], rowValidObs[r], p50SfmDist,
										rowMedReproj[r], isNonCollinear)) {
									keepFlags[r] = 0;
									++dropSfmSupport;
								}
							}
						}
					}
				}

				// Pass 2b: 3D local horizontal-surface consistency filter (removes floating zebra crossings
				// and flat-roof periodic aliasing without touching vertical/tilted facades).
				if (medCamAlt > 1e-3 && sfmSample.rows >= 20) {
					const double horizMinD3 = std::max(0.002 * medCamAlt, hasSfmDist ? std::min(0.0030 * medCamAlt, 0.45 * p50SfmDist) : 0.0);
					std::vector<int> horizPass1Idx;
					horizPass1Idx.reserve(pass1Rows.size());
					for (size_t idx = 0; idx < pass1Rows.size(); ++idx) {
						const int r = pass1Rows[idx];
						if (keepFlags[r] && rowAbsVertSin[r] < 0.34202 && rowDmin[idx] >= horizMinD3)
							horizPass1Idx.push_back(static_cast<int>(idx));
					}
					if (!horizPass1Idx.empty()) {
						const int nH = static_cast<int>(horizPass1Idx.size());
						const int kXY = std::min(20, sfmSample.rows);
						cv::Mat sfmXY = sfmSample.colRange(0, 2).clone();
						cv::Mat qXY(nH * 3, 2, CV_32FC1);
						for (int h = 0; h < nH; ++h) {
							const int r = pass1Rows[horizPass1Idx[h]];
							const float* row = lines3D.ptr<float>(r);
							float* p0 = qXY.ptr<float>(h * 3 + 0);
							float* p1 = qXY.ptr<float>(h * 3 + 1);
							float* p2 = qXY.ptr<float>(h * 3 + 2);
							p0[0] = row[1]; p0[1] = row[2];
							p1[0] = 0.5f * (row[1] + row[4]); p1[1] = 0.5f * (row[2] + row[5]);
							p2[0] = row[4]; p2[1] = row[5];
						}
						cv::Mat xyIds, xySqDists;
						safeLineKnn(sfmXY, qXY, xyIds, xySqDists, kXY);
						if (!xyIds.empty() && xyIds.rows == nH * 3 && xyIds.cols == kXY) {
							std::atomic<std::size_t> horizDropCnt{ 0 };
							const float* sfmData = sfmSample.ptr<float>();
							const int* xyIdsData = xyIds.ptr<int>();
#pragma omp parallel for schedule(dynamic, 256)
							for (int h = 0; h < nH; ++h) {
								const int p1i = horizPass1Idx[h];
								const int r = pass1Rows[p1i];
								const float* row = lines3D.ptr<float>(r);
								const cv::Vec3d P1(row[1], row[2], row[3]);
								const cv::Vec3d P2(row[4], row[5], row[6]);
								if (shouldDropBy3DHorizontalSurface(P1, P2, rowDmin[p1i], sfmData,
										xyIdsData + static_cast<size_t>(h) * 3 * kXY, kXY,
										rowAbsVertSin[r], medCamAlt, hasSfmDist ? p50SfmDist : 0.0)) {
									keepFlags[r] = 0;
									++horizDropCnt;
								}
							}
							dropHoriz3D = horizDropCnt.load();
						}
					}
				}
			}
		}

		if (medCamStep > 1e-6) {
			for (size_t idx = 0; idx < pass1Rows.size(); ++idx) {
				const int r = pass1Rows[idx];
				if (!keepFlags[r]) continue;
				if (shouldDropCollinearLowSupport(rowValidObs[r], rowCamPerp[r], medCamStep,
					rowVisRatio[r], hasSfmDist, rowDmed[idx], p50SfmDist, rowAbsVertSin[r], rowNVis[r])) {
					keepFlags[r] = 0;
					++dropCollinear;
				}
			}
		}

		std::vector<int> keepRows;
		keepRows.reserve(nRows);
		for (int r = 0; r < nRows; ++r) {
			if (keepFlags[r]) keepRows.push_back(r);
		}
		filteredLines3D.create(static_cast<int>(keepRows.size()), lines3D.cols, lines3D.type());
		for (size_t i = 0; i < keepRows.size(); ++i) {
			lines3D.row(keepRows[i]).copyTo(filteredLines3D.row(static_cast<int>(i)));
		}
		std::cout << "Final geometric filter: kept " << keepRows.size() << "/" << lines3D.rows
			<< " lines (dropped geom=" << dropGeom.load()
			<< ", bounds=" << dropBounds.load()
			<< ", cheirality=" << dropCheirality.load()
			<< ", grazing=" << dropGrazing.load()
			<< ", coplanar=" << dropCoplanar.load()
			<< ", visibility=" << dropVisibility.load()
			<< ", reproj=" << dropReproj.load()
			<< ", depth_plane=" << dropDepthPlane.load()
			<< ", sfm_support=" << dropSfmSupport
			<< ", horiz_3d=" << dropHoriz3D
			<< ", collinear=" << dropCollinear
			<< ", p50_sfm_dist=" << p50SfmDist
			<< ", med_alt=" << medCamAlt << ")" << std::endl;
	}

	// Export geometry and selected observation metadata from the same row list.
	const auto stats = exportLineResults(sfm->outFolder, filteredLines3D, spaceRec,
	                                     imgInfo.lines, *sfm->allImageNames(), sfm->worldOrigin);
	std::cout << "Exported " << stats.lines << " 3D lines with " << stats.observations
	          << " selected observations; excluded " << stats.excludedObservations
	          << " candidate observations" << std::endl;
	if (stats.invalidGeometry || stats.insufficientSupport)
		std::cout << "Skipped " << stats.invalidGeometry << " invalid geometries and "
		          << stats.insufficientSupport << " tracks with insufficient selected views"
		          << std::endl;
}
