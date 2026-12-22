#include "callELSRPP.h"
#include <iostream>
#include <string>
#include <tclap/CmdLine.h>
#include <tclap/CmdLineInterface.h>
#include <time.h>
#include <vector>
#include <filesystem>
#include <unordered_set>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <limits>

namespace {
bool nextNonEmptyLine(std::istream& input, std::string& line)
{
    while (std::getline(input, line))
        if (line.find_first_not_of(" \t\r\n") != std::string::npos)
            return true;
    return false;
}

// SingleImage.cpp expects every stored name to be relative to -i.
bool resolveImageName(const std::string& folder, std::string name, std::string& relative)
{
#ifdef _WIN32
    std::replace(name.begin(), name.end(), '/', '\\');
#else
    std::replace(name.begin(), name.end(), '\\', '/');
#endif
    std::filesystem::path p(name);
    const std::filesystem::path base(folder);
    std::filesystem::path direct;
    if (!p.is_absolute()) {
        try { direct = pathUnderRoot(base, p); }
        catch (const std::exception&) { return false; }
    }
    if (!p.is_absolute() && std::filesystem::is_regular_file(direct))
    {
        relative = p.string();
        return true;
    }
    std::filesystem::path flat;
    try { flat = pathUnderRoot(base, p.filename()); }
    catch (const std::exception&) { return false; }
    if (std::filesystem::is_regular_file(flat))
    {
        relative = p.filename().string();
        return true;
    }
    return false;
}
}

int read_PhotoScan(SfMManager *sfm, MatchManager *match, const std::string& calibrationFile = "")
{

    std::string inputFolder = sfm->inputFolder();
    std::string nvmFile = sfm->nvmFile();
    // check if NVM file exists
    if (!std::filesystem::exists(nvmFile))
    {
        std::cerr << "NVM file not found: " << nvmFile << std::endl;
        return -1;
    }

    // read NVM file
    std::ifstream nvm_file;
    nvm_file.open(nvmFile.c_str());
    if (!nvm_file)
    {
        std::cerr << "Cannot open NVM file: " << nvmFile << std::endl;
        return -1;
    }

    std::string nvm_line;
    if (!nextNonEmptyLine(nvm_file, nvm_line) || nvm_line.rfind("NVM_V3", 0) != 0)
    {
        std::cerr << "Expected NVM_V3 header in " << nvmFile << std::endl;
        return -1;
    }

    // read number of images
    if (!nextNonEmptyLine(nvm_file, nvm_line))
    {
        std::cerr << "Missing camera count in NVM file." << std::endl;
        return -1;
    }
    std::stringstream nvm_stream(nvm_line);
    unsigned int num_cams = 0;
    if (!(nvm_stream >> num_cams))
    {
        std::cerr << "Invalid camera count in NVM file." << std::endl;
        return -1;
    }


    if (num_cams == 0)
    {
        std::cerr << "No aligned cameras in NVM file!" << std::endl;
        return -1;
    }

    std::unordered_set<std::string> image_names;
    bool nonzeroRadial=false;

    struct CameraRecord
    {
        double focal_length, qw, qx, qy, qz, Cx, Cy, Cz;
    };
    std::vector<CameraRecord> camRecords;
    camRecords.reserve(num_cams);
    double maxAbsCoord = 0.0;

    for (unsigned int i = 0; i < num_cams; ++i)
    {
        if (!nextNonEmptyLine(nvm_file, nvm_line))
        {
            std::cerr << "NVM ends before camera " << i << std::endl;
            return -1;
        }

        // image filename
        std::string filename;

        // focal_length,quaternion,center,distortion
        double focal_length, qx, qy, qz, qw;
        double Cx, Cy, Cz, dist;

        nvm_stream.str("");
        nvm_stream.clear();
        nvm_stream.str(nvm_line);
        if (!(nvm_stream >> std::quoted(filename, char(34), char(0)) >> focal_length >> qw >> qx >> qy >> qz
                         >> Cx >> Cy >> Cz >> dist) || !std::isfinite(focal_length) || focal_length <= 0)
        {
            std::cerr << "Invalid camera record " << i << " in NVM file." << std::endl;
            return -1;
        }
        const double normq=std::sqrt(qw*qw+qx*qx+qy*qy+qz*qz);
        if (!std::isfinite(normq) || normq<1e-12 || !std::isfinite(Cx) || !std::isfinite(Cy) || !std::isfinite(Cz) ||
            std::max({std::abs(Cx),std::abs(Cy),std::abs(Cz),focal_length}) > std::numeric_limits<float>::max() || !std::isfinite(dist)) {
            std::cerr << "Invalid camera pose/intrinsics at camera " << i << std::endl; return -1;
        }
        qw/=normq; qx/=normq; qy/=normq; qz/=normq;
        nonzeroRadial = nonzeroRadial || std::abs(dist)>1e-12;
        std::string original_name = filename;
        if (!resolveImageName(inputFolder, filename, filename))
        {
            std::cerr << "Image not found under -i: " << original_name << std::endl;
            return -1;
        }
        if (!image_names.insert(filename).second)
        {
            std::cerr << "Two NVM cameras resolve to the same image: " << filename << std::endl;
            return -1;
        }

        sfm->addImageNames(filename);
        sfm->addCamsFocals(focal_length);
        maxAbsCoord = std::max({maxAbsCoord, std::abs(Cx), std::abs(Cy), std::abs(Cz)});
        camRecords.push_back({focal_length, qw, qx, qy, qz, Cx, Cy, Cz});
    }

    // Recenter large world coordinates (e.g. UTM) in double precision before float32 casts.
    cv::Vec3d worldOrigin(0.0, 0.0, 0.0);
    if (maxAbsCoord > 1e4)
    {
        for (const auto& rec : camRecords)
        {
            worldOrigin[0] += rec.Cx;
            worldOrigin[1] += rec.Cy;
            worldOrigin[2] += rec.Cz;
        }
        worldOrigin /= static_cast<double>(camRecords.size());
        std::cout << "Recentered large coordinates around (" << worldOrigin[0] << ", "
                  << worldOrigin[1] << ", " << worldOrigin[2] << ")" << std::endl;
    }
    sfm->worldOrigin = worldOrigin;

    cv::Mat R(3, 3, CV_32FC1);
    cv::Mat C(3, 1, CV_32FC1);
    for (unsigned int i = 0; i < num_cams; ++i)
    {
        const auto& rec = camRecords[i];
        const double qw = rec.qw, qx = rec.qx, qy = rec.qy, qz = rec.qz;

        // rotation and translation
        R.at<float>(0, 0) = static_cast<float>(1.0 - 2.0 * qy * qy - 2.0 * qz * qz);
        R.at<float>(0, 1) = static_cast<float>(2.0 * qx * qy - 2.0 * qz * qw);
        R.at<float>(0, 2) = static_cast<float>(2.0 * qx * qz + 2.0 * qy * qw);

        R.at<float>(1, 0) = static_cast<float>(2.0 * qx * qy + 2.0 * qz * qw);
        R.at<float>(1, 1) = static_cast<float>(1.0 - 2.0 * qx * qx - 2.0 * qz * qz);
        R.at<float>(1, 2) = static_cast<float>(2.0 * qy * qz - 2.0 * qx * qw);

        R.at<float>(2, 0) = static_cast<float>(2.0 * qx * qz - 2.0 * qy * qw);
        R.at<float>(2, 1) = static_cast<float>(2.0 * qy * qz + 2.0 * qx * qw);
        R.at<float>(2, 2) = static_cast<float>(1.0 - 2.0 * qx * qx - 2.0 * qy * qy);

        C.at<float>(0, 0) = static_cast<float>(rec.Cx - worldOrigin[0]);
        C.at<float>(1, 0) = static_cast<float>(rec.Cy - worldOrigin[1]);
        C.at<float>(2, 0) = static_cast<float>(rec.Cz - worldOrigin[2]);

        cv::Mat t = -R * C;

        cv::Mat Rt;
        cv::hconcat(R, t, Rt);

        sfm->addCamsRT(Rt);
        sfm->addCamsCenter(C.t());
    }

    CalibrationSet calibs;
    const bool useCalib = !calibrationFile.empty();
    if (useCalib)
    {
        calibs = loadCalibrationFile(calibrationFile);
    }

    if (nonzeroRadial && !useCalib)
        std::cerr << "NVM has nonzero radial coefficients. Reconstruction uses a centered pinhole model; images and observations must match that model." << std::endl;
    std::vector<float> xsize;
    std::vector<float> ysize;

    sfm->iniImageSize();
    sfm->iniCameraSize();
    int calibratedCount = 0;
    // read image size
    for (int i = 0; i < num_cams; i++)
    {

        printf("read image %d\n", i);

        int aw, ah, as;
        const std::string image_path = (std::filesystem::path(inputFolder) / sfm->iImageNames(i)).string();
        if (!get_image_size_without_decode_image(image_path.c_str(), &aw, &ah, &as) || aw <= 0 || ah <= 0)
        {
            std::cerr << "Cannot read image size: " << image_path << std::endl;
            return -1;
        }

        if (useCalib)
        {
            CameraCalibration calib;
            if (!calibs.resolve(sfm->iImageNames(i), aw, ah, calib))
            {
                std::cerr << "Missing or mismatched calibration for image " << sfm->iImageNames(i)
                          << " (" << aw << "x" << ah << ")" << std::endl;
                return -1;
            }
            sfm->setCameraCalibration(i, calib);
            sfm->setCamFocal(i, static_cast<float>(calib.f));
            ++calibratedCount;
        }

        xsize.push_back((float)aw / 2.0);
        ysize.push_back((float)ah / 2.0);

        sfm->addImSize(ah, aw, i);
        sfm->addCameraBySize(ah, aw, i);
    }
    if (useCalib)
    {
        std::cout << "Loaded full camera calibration for " << calibratedCount << " cameras from "
                  << calibrationFile << std::endl;
    }


    // read number of images
    if (!nextNonEmptyLine(nvm_file, nvm_line))
    {
        std::cerr << "Missing point count in NVM file." << std::endl;
        return -1;
    }
    nvm_stream.str("");
    nvm_stream.clear();
    nvm_stream.str(nvm_line);
    unsigned int num_points = 0;
    if (!(nvm_stream >> num_points) || num_points == 0)
    {
        std::cerr << "NVM has no sparse points; ELSRPP needs 3D points with image observations."
                  << std::endl;
        return -1;
    }

    // read features (for image similarity calculation)
    cv::Mat mscores = cv::Mat::zeros(num_cams, num_cams, CV_32SC1);

    std::vector<uint> cam_IDs;
    sfm->initialImagePoints();

    std::vector<cv::Vec3f> allPoints3D;
    allPoints3D.reserve(num_points);
    std::vector<std::vector<cv::Vec3f>> perCamPts(num_cams);
    sfm->multiPoints.reserve(num_points);

    std::vector<double> sampleReprojErrs;
    sampleReprojErrs.reserve(25000);
    std::size_t undistortedObsCount = 0;
    std::size_t undistortFailedObsCount = 0;

    for (unsigned int i = 0; i < num_points; ++i)
    {
        // 3D position
        if (!nextNonEmptyLine(nvm_file, nvm_line))
        {
            std::cerr << "NVM ends before point " << i << std::endl;
            return -1;
        }
        std::istringstream iss_point3D(nvm_line);
        double px, py, pz, colR, colG, colB;
        if (!(iss_point3D >> px >> py >> pz >> colR >> colG >> colB))
        {
            std::cerr << "Invalid point record " << i << std::endl;
            return -1;
        }

        allPoints3D.emplace_back(
            static_cast<float>(px - worldOrigin[0]),
            static_cast<float>(py - worldOrigin[1]),
            static_cast<float>(pz - worldOrigin[2]));
        //  num of views for each 3D points
        unsigned int num_views = 0;
        if (!(iss_point3D >> num_views) || num_views == 0)
        {
            std::cerr << "Point " << i << " has no image observations." << std::endl;
            return -1;
        }

        unsigned int camID, siftID;
        float posX, posY;

        cv::Mat points(static_cast<int>(num_views), 3, CV_32FC1);
        float *ptsPtr = points.ptr<float>();
        for (unsigned int j = 0; j < num_views; ++j)
        {
            if (!(iss_point3D >> camID >> siftID >> posX >> posY) || camID >= num_cams)
            {
                std::cerr << "Invalid observation at point " << i << std::endl;
                return -1;
            }

            double u_rect = static_cast<double>(posX) + static_cast<double>(xsize[camID]);
            double v_rect = static_cast<double>(posY) + static_cast<double>(ysize[camID]);
            float camPtX = posX;
            float camPtY = posY;
            if (sfm->hasCameraCalibration(static_cast<int>(camID)))
            {
                double u_u = 0.0, v_u = 0.0;
                if (sfm->cameraCalibration(static_cast<int>(camID)).undistortMetashapePixel(u_rect, v_rect, u_u, v_u))
                {
                    u_rect = u_u;
                    v_rect = v_u;
                    camPtX = static_cast<float>(u_rect - static_cast<double>(xsize[camID]));
                    camPtY = static_cast<float>(v_rect - static_cast<double>(ysize[camID]));
                    ++undistortedObsCount;
                }
                else
                {
                    ++undistortFailedObsCount;
                }
            }

            cam_IDs.push_back(camID);

            perCamPts[camID].emplace_back(camPtX, camPtY, static_cast<float>(i + 1));

            ptsPtr[j * 3 + 0] = static_cast<float>(camID);
            ptsPtr[j * 3 + 1] = static_cast<float>(u_rect);
            ptsPtr[j * 3 + 2] = static_cast<float>(v_rect);

            if (i < 5000)
            {
                const float* P = sfm->iCameraMatPtr(static_cast<int>(camID));
                const cv::Vec3f& pt = allPoints3D.back();
                const double z = static_cast<double>(P[8]) * pt[0] + static_cast<double>(P[9]) * pt[1] +
                                 static_cast<double>(P[10]) * pt[2] + static_cast<double>(P[11]);
                if (z > 1e-4)
                {
                    const double up = (static_cast<double>(P[0]) * pt[0] + static_cast<double>(P[1]) * pt[1] +
                                       static_cast<double>(P[2]) * pt[2] + static_cast<double>(P[3])) / z;
                    const double vp = (static_cast<double>(P[4]) * pt[0] + static_cast<double>(P[5]) * pt[1] +
                                       static_cast<double>(P[6]) * pt[2] + static_cast<double>(P[7])) / z;
                    const double err = std::hypot(up - u_rect, vp - v_rect);
                    if (std::isfinite(err))
                        sampleReprojErrs.push_back(err);
                }
            }
        }

        sfm->multiPoints.push_back(std::move(points));

        for (size_t ii = 0; ii < cam_IDs.size(); ii++)
            for (size_t jj = ii + 1; jj < cam_IDs.size(); jj++)
            {
                mscores.at<int>(cam_IDs[ii], cam_IDs[jj])++;
                mscores.at<int>(cam_IDs[jj], cam_IDs[ii])++;
            }

        cam_IDs.clear();
    }

    if (!allPoints3D.empty())
        sfm->add_points_space3D(cv::Mat(static_cast<int>(allPoints3D.size()), 3, CV_32FC1, allPoints3D.data()).clone());
    for (unsigned int camID = 0; camID < num_cams; ++camID)
    {
        if (!perCamPts[camID].empty())
            sfm->addImagePoints(static_cast<int>(camID),
                cv::Mat(static_cast<int>(perCamPts[camID].size()), 3, CV_32FC1, perCamPts[camID].data()).clone());
    }


    match->addConnectScore(mscores);

    if (!sampleReprojErrs.empty())
    {
        double sumErr = 0.0;
        for (double e : sampleReprojErrs) sumErr += e;
        std::sort(sampleReprojErrs.begin(), sampleReprojErrs.end());
        const double meanErr = sumErr / static_cast<double>(sampleReprojErrs.size());
        const double p50Err = sampleReprojErrs[sampleReprojErrs.size() / 2];
        const double p90Err = sampleReprojErrs[(sampleReprojErrs.size() * 9) / 10];
        std::cout << "NVM 2D observation sanity check (n=" << sampleReprojErrs.size()
                  << ", undistorted=" << undistortedObsCount
                  << ", failed=" << undistortFailedObsCount
                  << "): mean=" << meanErr << "px, p50=" << p50Err
                  << "px, p90=" << p90Err << "px" << std::endl;
    }

    nvm_file.close();

    return 1;
}

int runPhotoScan(int argc, char *argv[])
{

#pragma region TCLAP cmd line trans

    TCLAP::CmdLine cmd("ELSRPP PhotoScan NVM"); // introduction of the program
    TCLAP::ValueArg<std::string> inputArg("i", "input_folder", "folder containing the images", true, ".", "string");
    cmd.add(inputArg);
    TCLAP::ValueArg<std::string> nvmArg("m", "nvmfile", "NVM_V3 exported by PhotoScan/Metashape", true, ".", "string");
    cmd.add(nvmArg);

    TCLAP::ValueArg<std::string> calibArg("c", "calibration", "Optional camera calibration file (.xml or .json)", false, "", "string");
    cmd.add(calibArg);

    TCLAP::ValueArg<std::string> outputArg("o", "out_folder", "folder containing the images", true, ".", "string");
    cmd.add(outputArg);

    TCLAP::ValueArg<std::string> lineExtMethod("l", "line_ext_method",
                                               "line extraction method, if designate this command,"
                                               " the line file should exist in the same folder with image files, and "
                                               "the naming rule of line file should follow:\n"
                                               "-l lsd\n"
                                               "-l ag3line\n"
                                               "-l edline\n",
                                               false, "lsd", "string");
    cmd.add(lineExtMethod);
    TCLAP::ValueArg<int> maxSize("s", "max_image_size", "the maximum size of input image", false, 99999, "int");
    cmd.add(maxSize);
    TCLAP::ValueArg<int> max_LineNum("n", "max_line_num", "the maximum line number of input lines", false, 99999,
                                     "int");
    cmd.add(max_LineNum);
    TCLAP::ValueArg<int> topKArg("", "top-k", "maximum match hypotheses per line and image pair",
                               false, 1, "int");
    cmd.add(topKArg);
    TCLAP::ValueArg<int> threadsArg("t", "threads", "number of OpenMP threads (0 = auto/OMP_NUM_THREADS)",
                                    false, 0, "int");
    cmd.add(threadsArg);
    cmd.parse(argc, argv);
#pragma endregion

    clock_t start;
    start = clock();

    std::string inputFolder = inputArg.getValue().c_str();
    std::string outFolder = outputArg.getValue().c_str();
    std::string nvmFile = nvmArg.getValue().c_str();
    std::string lineType = lineExtMethod.getValue();
    int maxwidth = maxSize.getValue();
    int maxLineNum = max_LineNum.getValue();

    SfMManager sfm(nvmFile, inputFolder, outFolder);
    MatchManager match;

    // read .nvm of PhotoScan/Metashape
    if (read_PhotoScan(&sfm, &match, calibArg.getValue()) < 0)
        return 1;
    std::cout << "process photoscan nvm in " << (float)(clock() - start) / CLOCKS_PER_SEC << "s" << std::endl;

    // The existing line cache uses the image name as part of its output path.
    // Preserve relative image subdirectories when they occur in the NVM.
    for (int i = 0; i < sfm.camsNumber(); ++i)
    {
        const auto parent = std::filesystem::path(sfm.iImageNames(i)).parent_path();
        if (!parent.empty())
            std::filesystem::create_directories(std::filesystem::path(outFolder) / lineType / parent);
    }

    elsrpp(&sfm, &match, lineType, maxwidth, maxLineNum, topKArg.getValue(), threadsArg.getValue());

    return 0;
}

int main(int argc, char *argv[])
{
    std::cerr << std::unitbuf;
    try { return runPhotoScan(argc, argv); }
    catch (const std::exception& e)
    {
        std::cerr << "Reconstruction failed: " << e.what() << std::endl;
        return 1;
    }
}

