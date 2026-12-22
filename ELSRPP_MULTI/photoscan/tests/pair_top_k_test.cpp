#include "PairMatch.h"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

void checkMatches(int topK, const std::vector<std::pair<int, int>>& expected)
{
    MatchManager match;
    match.addConnectScore((cv::Mat_<int>(2, 2) << 0, 50, 50, 0));
    match.initializeM(10, 50);

    const cv::Mat camera1 = (cv::Mat_<float>(3, 4) << 100, 0, 20, 0, 0, 100, 20, 0, 0, 0, 1, 0);
    const cv::Mat camera2 = (cv::Mat_<float>(3, 4) << 100, 0, 20, -100, 0, 100, 20, 0, 0, 0, 1, 0);
    const cv::Mat fundamental = (cv::Mat_<float>(3, 3) << 0, 0, 0, 0, 0, -1, 0, 1, 0);
    cv::Mat cameraBlock = camera1.colRange(0, 3).t();
    float center[] = {0, 0, 0};
    cv::Mat lines1 = (cv::Mat_<float>(2, 7) << 50, 11, 50, 89, 50, 50, 78,
                                              50, 12, 50, 88, 50, 50, 76);
    cv::Mat lines2 = (cv::Mat_<float>(4, 7) << 42, 10, 42, 90, 42, 50, 80,
                                              40, 10, 40, 90, 40, 50, 80,
                                              41, 10, 41, 90, 41, 50, 80,
                                              43, 10, 43, 90, 43, 50, 80);
    cv::Mat targetMap;
    createMap(100, 100, lines2, targetMap);
    float homographies[] = {50, 50, 1, 0, -10, 0, 1, 0, 0, 0, 1};
    float depth[] = {5, 30, 5, 30, 5, 30, 5, 30};
    int homographyIds[] = {0, 0};
    int planeLines[] = {0, 0, 1, 1};
    guidedMatching(&match, 0, 1, 0, lines1.ptr<float>(), depth, homographyIds, lines2.ptr<float>(),
                   targetMap, lines1.rows, lines2.rows, homographies, nullptr, planeLines, 1,
                   camera1, camera2, fundamental, cameraBlock.ptr<float>(), center, nullptr, nullptr,
                   1, 2, 100, 100, topK);

    const cv::Mat& pairs = *match.matcheArrPtr(0);
    const cv::Mat& segments = *match.line3DArrPtr(0);
    if (pairs.rows != expected.size() || segments.rows != pairs.rows || !cv::checkRange(segments))
    {
        std::cerr << "Expected " << expected.size() << " hypotheses, got " << pairs.rows
                  << " matches and " << segments.rows << " segments\n" << pairs << '\n';
        throw std::runtime_error("Unexpected top-k hypothesis count or coordinates for K=" + std::to_string(topK));
    }
    for (int row = 0; row < pairs.rows; ++row)
    {
        if (std::pair{pairs.at<int>(row, 0), pairs.at<int>(row, 2)} != expected[row])
            throw std::runtime_error("Unexpected top-k rank or source/target for K=" + std::to_string(topK));
    }
}

} // namespace

int main()
{
    try
    {
        checkMatches(1, {{0, 1}});
        checkMatches(2, {{0, 1}, {0, 2}, {1, 1}, {1, 2}});
        checkMatches(3, {{0, 1}, {0, 2}, {0, 0}, {1, 1}, {1, 2}, {1, 0}});
        checkMatches(10, {{0, 1}, {0, 2}, {0, 0}, {1, 1}, {1, 2}, {1, 0}});
        std::cout << "PASS: top-k pair hypotheses and legacy one-to-one matching\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
