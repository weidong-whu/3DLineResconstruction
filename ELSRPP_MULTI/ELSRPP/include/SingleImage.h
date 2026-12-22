#pragma once
#include <iostream>
#include <vector>
#include<string>
#include <opencv2/core.hpp>
#include"SfMManager.h"


void parallel_2lines(float* lines, int size, float costhre, float distmin, float distmax, cv::Mat& ppl_);

void callCrossPt(cv::Mat* lp_Mf, float* lines, int size, float costhre, float dist);

int processImage(SfMManager* sfm, int i,
	float costhre, float dist, int inter_support_num, int maxwidth, std::string lineType,int maxlineNum);

void maxMinPt(int feature_size, int support_num, float *spacepoints, int *inter_knn, float *CM, float *out_range);

void maxMinPtPlane(int feature_size, int support_num, const float *query_xy, int query_stride,
                   const float *spacepoints, const int *inter_knn, const float *CM,
                   float *out_range, float *out_surface = nullptr, float max_img_dim = 0.0f);