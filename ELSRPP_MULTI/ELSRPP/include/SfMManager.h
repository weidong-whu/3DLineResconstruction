#pragma once
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/opencv.hpp>
#include<string>
#include "CameraCalibration.h"
#include "ReadLoad.h"

class SfMManager
{
	std::vector<std::string> imageNames;
	std::vector<float> camsFocals;
	std::vector<cv::Mat> camsRT;

	cv::Mat camera33Trans;
	cv::Mat camsCenters;
	cv::Mat points3D;
	cv::Mat cameraMat;
	cv::Mat imSizes;
	std::vector<CameraCalibration> camsCalib;
	std::vector<uint8_t> hasCamsCalib;

	std::string nvmFile_;
	int cams_number = 0;

	std::vector<int> imageLineSize;
	std::vector<cv::Mat> imagePoints;
	std::vector<cv::Mat> junctionLines;
	std::vector<cv::Mat> parraLines;
	std::vector<cv::Mat> imageLines;

public:

	std::string sfmType;
	std::string inFolder;
	std::string outFolder;
	std::string params_prefix;

	int knn_image = 10;
	int conectionNum = 50;

	void addImageNames(std::string image_name);
	std::string iImageNames(int i);
	std::vector<std::string>*allImageNames();

	void addImagePoints(int imageID, cv::Mat pt);
	void initialImagePoints();

	cv::Mat* iJunctionLines(int imageID);
	cv::Mat* iParraLines(int imageID);
	cv::Mat* iImageLines(int imageID);
	cv::Mat getImageLines(int imageID);

	void addCamsFocals(float focal_length);
	void setCamFocal(int i, float focal_length);
	float iCamsFocals(int i);

	void setCameraCalibration(int i, const CameraCalibration& calib);
	bool hasCameraCalibration(int i) const;
	const CameraCalibration& cameraCalibration(int i) const;

	void addCamsRT(cv::Mat Rt);

	void addCamsCenter(cv::Mat C);

	void addCameraBySize(int rows, int cols, int i);
	void addCamera(cv::Mat CM_i,int i);
	float* iCameraMatPtr(int i);
	cv::Mat iCameraMat(int i);
	cv::Mat* iImagePointsPtr(int i);
	cv::Mat iCameraCenter(int i);

	void add_points_space3D(cv::Mat pos3D);
	float* points3D_ptr(); 
	const cv::Mat& points3DMat() const { return points3D; }

	int camsNumber();

	std::string inputFolder();
	std::string nvmFile();

	SfMManager(std::string params_prefix, std::string imageFolder, std::string outputFolder);

	void iniImageSize();
	void iniCameraSize();
	void setImageLineSize(int lineSize, int i);
	int iImageLineSize(int i);

	void addImSize(int row,int col, int i);

	void iImSize(int i,int&row,int &col);

	float* iCamera33TransPtr(int i);

	float* iCameraCenterPtr(int i);


	std::vector<cv::Mat> multiPoints;
	cv::Vec3d worldOrigin{0.0, 0.0, 0.0};

};

