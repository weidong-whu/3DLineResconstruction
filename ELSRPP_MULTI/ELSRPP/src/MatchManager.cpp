#include <algorithm>
#include "MatchManager.h"
void MatchManager::image2imageScore(int im1, int im2, int &score)
{
    score = connectScore.at<int>(im1, im2);
}

static void analysis_match(cv::Mat mscores, cv::Mat &imidx_Mf, int knn, int minconnect)
{

    int ind;

    cv::Mat used = cv::Mat::zeros(mscores.rows, mscores.cols, CV_32SC1);

    cv::Mat per_pair(1, 2, CV_32FC1);

    for (int i = 0; i < mscores.cols; i++)
    {
        cv::Mat sortID;
        cv::sortIdx(mscores.row(i), sortID, cv::SORT_DESCENDING);
        for (int j = 0; j < std::min(knn, mscores.cols); j++)
        {
            ind = sortID.at<int>(0, j);

            if (used.at<int>(ind, i) == 1 || used.at<int>(i, ind) == 1)
                continue;

            if (mscores.at<int>(i, ind) < minconnect)
                break;

            per_pair.at<float>(0, 0) = i;
            per_pair.at<float>(0, 1) = ind;
            imidx_Mf.push_back(per_pair);

            used.at<int>(ind, i) = 1;
            used.at<int>(i, ind) = 1;
        }
    }
}

void MatchManager::initializeM(int knn, int minconnect)
{
    analysis_match(connectScore, pairIndex, knn, minconnect);

    matchNums = pairIndex.rows;
    line3DArr.resize(matchNums);
    matcheArr.resize(matchNums);
}

void MatchManager::addConnectScore(cv::Mat connectScore_)
{
    connectScore_.copyTo(connectScore);
}

void MatchManager::iPairIndex(int i, int &ind1, int &ind2)
{
    ind1 = pairIndex.at<float>(i, 0);
    ind2 = pairIndex.at<float>(i, 1);
}

int MatchManager::matchSize()
{
    return matchNums;
}

void MatchManager::pushMatch(cv::Mat match_cell, int i)
{
    matcheArr[i].push_back(match_cell);
}

void MatchManager::addLine3D(cv::Mat lineCell, int i)
{
    line3DArr[i].push_back(lineCell);
}

cv::Mat *MatchManager::line3DArrPtr(int i)
{
    return &line3DArr[i];
}

cv::Mat *MatchManager::matcheArrPtr(int i)
{
    return &matcheArr[i];
}

