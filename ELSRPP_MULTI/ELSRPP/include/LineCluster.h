//
//  LineCluster.h
//  line cluster
//
//  Created by Alexxxxx on 2024/7/14.
//
#ifndef LINECLUSTER_PROGRAM
#define LINECLUSTER_PROGRAM

#include <fstream>
#include <iostream>
#include <istream>
#include <random>

#include <Eigen/Dense>
#include <boost/math/distributions/normal.hpp>
#include <nlopt.hpp>
#include <opencv2/opencv.hpp>

#include "LineSweep.h"
#include "nfa.h"

void normalBuild(const std::vector<cv::Mat>& multiPoints, SFM_INFO &sfmInfo, const IMG_INFO &imgInfo, ARR_INFO &arrInfo);
void callAdaptiveLineCluster(SFM_INFO &sfmInfo, const IMG_INFO &imgInfo, ARR_INFO &arrInfo, SPACE_REC &spaceRec);
cv::Mat colinearRefine(const IMG_INFO &imgInfo, const SPACE_REC &spaceRec, PARAMS param);
cv::Mat coplanarRef(const IMG_INFO &imgInfo, const SPACE_REC &spaceRec, PARAMS param);
cv::Mat lineGrow1(const IMG_INFO &imgInfo, const SPACE_REC &spaceRec, const cv::Mat &control3D, const cv::Mat &reviseID, PARAMS param);
cv::Mat lineGrow2(const IMG_INFO &imgInfo, const SPACE_REC &spaceRec, const cv::Mat &revised3D, const cv::Mat &reviseID, PARAMS param);
cv::Mat extractMaxLine(const cv::Mat &line1, const cv::Mat &line2);
cv::Mat multiReconstruction(cv::Mat lines3D, const IMG_INFO &imgInfo, const SPACE_REC &spaceRec, PARAMS param);
void divideSpaceLine(cv::Mat &r_control3D, cv::Mat &r_reviseID, const cv::Mat &colinearRef, const cv::Mat &planeRef);
void lineCluster(SfMManager *sfm, MergeProcess *mergeProc);

#endif // !LINECLUSTER_PROGRAM
