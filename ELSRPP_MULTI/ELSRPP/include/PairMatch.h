#pragma once
#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>

#include"SfMManager.h"
#include"MatchManager.h"

void findHomography(float* inter_range,
	float* lpsm, int lpsm_size, float* lpsn, int lpsn_size, int* plMap, float* lm, float* ln,
	cv::Mat CM_Mf, cv::Mat CN_Mf, cv::Mat Ae_Mf, cv::Mat F_Mf, float* M1Trans, float* C1Trans,
	int imr, int imc, cv::Mat& match_H, cv::Mat& match_plane, cv::Mat& plane_line, float error_max, float max_ang, int index,
	const float* line_range1 = nullptr, const float* line_range2 = nullptr);

void findPLHomography(
	cv::Mat ppl1, cv::Mat ppl2, int* plMap, float* lm, float* ln,
	cv::Mat lmrange,
	cv::Mat CM_Mf, cv::Mat CN_Mf, cv::Mat Ae_Mf, cv::Mat F_Mf, float* M1Trans, float* C1Trans,
	int imr, int imc, cv::Mat& match_H, cv::Mat& match_plane, cv::Mat& plane_line, float error_max, float max_ang, int index,
	const float* line_range2 = nullptr);

void line2KDtree(cv::Mat lines_Mf, cv::Mat homo_Mf, cv::Mat* inter_knn_Mi, int support_H_num);
void createMap(int imr, int imc, cv::Mat inter_lines_Mf, cv::Mat lines_Mf,
	cv::Mat& inter_map_);

void createMap(int imr, int imc, cv::Mat lines_Mf,
	cv::Mat& inter_map_);

void guidedMatching(
	MatchManager* match, int mid1, int mid2, int task_id,
	float* lines1, float* lines_range, int* lines1_knn,
	float* lines2, cv::Mat line2_map,
	int lsize1, int lsize2,
	float* homos, float* planes, int* planes_line_id, int  hom_size,
	cv::Mat  CM, cv::Mat  CN, cv::Mat  F,
	float* M1, float* C1, float* M2, float* C2,
	int knn_num, float dist,
	int imr, int imc, int topK = 1,
	const float* lines_range2 = nullptr);
void matchPair(
	SfMManager* sfm,
	MatchManager* match,
	int match_ind,
	float error_max,
	float ang_max,
	int topK = 1);

