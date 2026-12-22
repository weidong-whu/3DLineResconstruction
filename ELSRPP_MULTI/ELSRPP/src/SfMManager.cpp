#include "SfMManager.h"
#include "BasicMath.h"
#include "Parameters.h"
#include <fstream>

void SfMManager::addImSize(int row, int col, int i)
{
    imSizes.at<float>(i, 0) = row;
    imSizes.at<float>(i, 1) = col;
}

void SfMManager::iniImageSize()
{
    imSizes = cv::Mat(cams_number, 2, CV_32FC1);
    imageLineSize.resize(cams_number, 0);
}

void SfMManager::setImageLineSize(int lineSize, int i)
{
    imageLineSize[i] = lineSize;
}

void SfMManager::iniCameraSize()
{
    cameraMat = cv::Mat(cams_number, 12, CV_32FC1);
    camera33Trans = cv::Mat(cams_number, 9, CV_32FC1);
    camsCalib.assign(cams_number, CameraCalibration{});
    hasCamsCalib.assign(cams_number, 0);
}

SfMManager::SfMManager(std::string params_prefix, std::string imageFolder, std::string outputFolder)
{
    if (params_prefix.size() >= 3 && params_prefix.compare(params_prefix.size() - 3, 3, "nvm") == 0)
    {
        sfmType = "vsfm";
        nvmFile_ = params_prefix;
    }
    else
    {

        this->params_prefix = params_prefix;
        sfmType = "pixel4d";
    }

    inFolder = imageFolder;
    outFolder = outputFolder;

    createOutputDirectory(outputFolder);
}

std::string SfMManager::inputFolder()
{
    return inFolder;
}

std::string SfMManager::nvmFile()
{
    return nvmFile_;
}

void SfMManager::addImagePoints(int imageID, cv::Mat pt)
{
    imagePoints[imageID].push_back(pt);
}

cv::Mat *SfMManager::iJunctionLines(int imageID)
{
    return &junctionLines[imageID];
}
cv::Mat *SfMManager::iParraLines(int imageID)
{
    return &parraLines[imageID];
}

cv::Mat *SfMManager::iImageLines(int imageID)
{
    return &imageLines[imageID];
}


void SfMManager::initialImagePoints()
{
    imagePoints.resize(cams_number);
    junctionLines.resize(cams_number);
    imageLines.resize(cams_number);
    parraLines.resize(cams_number);
}

void SfMManager::addImageNames(std::string image_name)
{
    imageNames.push_back(image_name);
    cams_number++;
}

std::string SfMManager::iImageNames(int i)
{
    return imageNames[i];
}

void SfMManager::addCamsFocals(float focal_length)
{
    camsFocals.push_back(focal_length);
}

void SfMManager::setCamFocal(int i, float focal_length)
{
    camsFocals[i] = focal_length;
}

float SfMManager::iCamsFocals(int i)
{
    return camsFocals[i];
}

void SfMManager::setCameraCalibration(int i, const CameraCalibration& calib)
{
    if (i >= 0 && i < static_cast<int>(camsCalib.size()))
    {
        camsCalib[i] = calib;
        hasCamsCalib[i] = calib.valid() ? 1 : 0;
    }
}

bool SfMManager::hasCameraCalibration(int i) const
{
    return i >= 0 && i < static_cast<int>(hasCamsCalib.size()) && hasCamsCalib[i] != 0;
}

const CameraCalibration& SfMManager::cameraCalibration(int i) const
{
    return camsCalib.at(i);
}

void SfMManager::addCamsRT(cv::Mat Rt)
{
    camsRT.push_back(Rt);
}

void SfMManager::addCamsCenter(cv::Mat C)
{
    camsCenters.push_back(C);
}

void SfMManager::add_points_space3D(cv::Mat pos3D)
{
    points3D.push_back(pos3D);
}

int SfMManager::camsNumber()
{
    return cams_number;
}

float *SfMManager::points3D_ptr()
{
    return (float *)points3D.data;
}

cv::Mat SfMManager::iCameraMat(int i)
{
    return cameraMat.rowRange(i, i + 1).clone().reshape(0, 3);
}

void SfMManager::iImSize(int i, int &row, int &col)
{
    row = imSizes.at<float>(i, 0);
    col = imSizes.at<float>(i, 1);
}


float *SfMManager::iCameraMatPtr(int i)
{
    return (float *)cameraMat.data + cameraMat.cols * i;
}

std::vector<std::string> *SfMManager::allImageNames()
{
    return &imageNames;
}


void SfMManager::addCameraBySize(int rows, int cols, int i)
{
    cv::Mat K = cv::Mat::zeros(3, 3, CV_32FC1);
    K.at<float>(0, 0) = iCamsFocals(i);
    K.at<float>(1, 1) = iCamsFocals(i);
    K.at<float>(0, 2) = cols / 2.0;
    K.at<float>(1, 2) = rows / 2.0;
    K.at<float>(2, 2) = 1;

    cv::Mat CM_i = K * camsRT[i];
    for (int k = 0; k < 12; k++)
        cameraMat.at<float>(i, k) = ((float *)CM_i.data)[k];

    cv::Mat M = CM_i.colRange(0, 3).clone().t();
    for (int k = 0; k < 9; k++)
        camera33Trans.at<float>(i, k) = ((float *)M.data)[k];
}

void SfMManager::addCamera(cv::Mat CM_i, int i)
{

    for (int k = 0; k < 12; k++)
        cameraMat.at<float>(i, k) = ((float *)CM_i.data)[k];

    cv::Mat M = CM_i.colRange(0, 3).clone().t();
    for (int k = 0; k < 9; k++)
        camera33Trans.at<float>(i, k) = ((float *)M.data)[k];
}


int SfMManager::iImageLineSize(int i)
{
    return imageLineSize[i];
}

float *SfMManager::iCamera33TransPtr(int i)
{
    return (float *)(camera33Trans.data) + i * camera33Trans.cols;
}

float *SfMManager::iCameraCenterPtr(int i)
{
    return (float *)(camsCenters.data) + i * 3;
}

cv::Mat *SfMManager::iImagePointsPtr(int i)
{
    return &imagePoints[i];
}

cv::Mat SfMManager::iCameraCenter(int i)
{
    return camsCenters.row(i);
}

cv::Mat SfMManager::getImageLines(int imageID)
{
    return imageLines[imageID];
}
