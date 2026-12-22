#pragma once
#include <opencv2/opencv.hpp>
#include <fstream>
#include <filesystem>  // C++17
#include <iostream>

void createOutputDirectory(const std::string& pathStr);

void saveMatBinary(const std::string& filename, const cv::Mat& mat);

cv::Mat loadMatBinary(const std::string& filename);

std::filesystem::path pathUnderRoot(const std::filesystem::path& root, const std::filesystem::path& relative);
