#pragma once

#include <vector>
#include <opencv2/core.hpp>

class MatchManager
{
public:
    void iPairIndex(int i, int& ind1, int& ind2);
    int matchSize();
    void pushMatch(cv::Mat match_cell, int i);
    void addLine3D(cv::Mat lineCell, int i);
    void image2imageScore(int im1, int im2, int& score);
    void addConnectScore(cv::Mat connectScore);
    cv::Mat* matcheArrPtr(int i);
    cv::Mat* line3DArrPtr(int i);
    void initializeM(int knn, int minconnect);

private:
    std::vector<cv::Mat> line3DArr;
    std::vector<cv::Mat> matcheArr;
    cv::Mat connectScore;
    cv::Mat pairIndex;
    int matchNums = 0;
};
