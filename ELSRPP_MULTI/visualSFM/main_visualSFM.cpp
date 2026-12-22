#include "callELSRPP.h"
#include <iostream>
#include <string>
#include <tclap/CmdLine.h>
#include <tclap/CmdLineInterface.h>
#include <time.h>
#include <vector>

int read_VisualSfM(SfMManager *sfm, MatchManager *match)
{

    std::string inputFolder = sfm->inputFolder();
    std::string nvmFile = sfm->nvmFile();
    // check if NVM file exists
    if (!std::filesystem::exists(nvmFile))
    {
        std::cerr << "No  NVM file!" << std::endl;
        return -1;
    }

    // read NVM file
    std::ifstream nvm_file;
    nvm_file.open(nvmFile.c_str());

    std::string nvm_line;
    std::getline(nvm_file, nvm_line); // ignore first line...
    std::getline(nvm_file, nvm_line); // ignore second line...

    // read number of images
    std::getline(nvm_file, nvm_line);
    std::stringstream nvm_stream(nvm_line);
    unsigned int num_cams;
    nvm_stream >> num_cams;


    if (num_cams == 0)
    {
        std::cerr << "No aligned cameras in NVM file!" << std::endl;
        return -1;
    }

    // read camera data (sequentially)

    cv::Mat R(3, 3, CV_32FC1);
    cv::Mat C(3, 1, CV_32FC1);


    for (unsigned int i = 0; i < num_cams; ++i)
    {
        std::getline(nvm_file, nvm_line);

        // image filename
        std::string filename;

        // focal_length,quaternion,center,distortion
        double focal_length, qx, qy, qz, qw;
        double Cx, Cy, Cz, dist;

        nvm_stream.str("");
        nvm_stream.clear();
        nvm_stream.str(nvm_line);
        nvm_stream >> filename >> focal_length >> qw >> qx >> qy >> qz;
        nvm_stream >> Cx >> Cy >> Cz >> dist;

        sfm->addImageNames(filename);
        sfm->addCamsFocals(focal_length);

        // rotation amd translation
        R.at<float>(0, 0) = 1.0 - 2.0 * qy * qy - 2.0 * qz * qz;
        R.at<float>(0, 1) = 2.0 * qx * qy - 2.0 * qz * qw;
        R.at<float>(0, 2) = 2.0 * qx * qz + 2.0 * qy * qw;

        R.at<float>(1, 0) = 2.0 * qx * qy + 2.0 * qz * qw;
        R.at<float>(1, 1) = 1.0 - 2.0 * qx * qx - 2.0 * qz * qz;
        R.at<float>(1, 2) = 2.0 * qy * qz - 2.0 * qx * qw;

        R.at<float>(2, 0) = 2.0 * qx * qz - 2.0 * qy * qw;
        R.at<float>(2, 1) = 2.0 * qy * qz + 2.0 * qx * qw;
        R.at<float>(2, 2) = 1.0 - 2.0 * qx * qx - 2.0 * qy * qy;

        C.at<float>(0, 0) = Cx;
        C.at<float>(1, 0) = Cy;
        C.at<float>(2, 0) = Cz;

        cv::Mat t = -R * C;

        cv::Mat Rt;
        cv::hconcat(R, t, Rt);

        sfm->addCamsRT(Rt);
        sfm->addCamsCenter(C.t());


    }

    std::vector<float> xsize;
    std::vector<float> ysize;

    sfm->iniImageSize();
    sfm->iniCameraSize();
    // read image size
    for (int i = 0; i < num_cams; i++)
    {

        printf("read image %d\n", i);

        int aw, ah, as;
        get_image_size_without_decode_image((inputFolder + "/" + sfm->iImageNames(i)).c_str(), &aw, &ah, &as);

        xsize.push_back((float)aw / 2.0);
        ysize.push_back((float)ah / 2.0);

        sfm->addImSize(ah, aw, i);
        sfm->addCameraBySize(ah, aw, i);
    }


    // read number of images
    std::getline(nvm_file, nvm_line); // ignore line...
    std::getline(nvm_file, nvm_line);
    nvm_stream.str("");
    nvm_stream.clear();
    nvm_stream.str(nvm_line);
    unsigned int num_points;
    nvm_stream >> num_points;

    // read features (for image similarity calculation)
    cv::Mat pos3D(1, 3, CV_32FC1);

    cv::Mat mscores = cv::Mat::zeros(num_cams, num_cams, CV_32SC1);

    std::vector<uint> cam_IDs;
    sfm->initialImagePoints();


    for (unsigned int i = 0; i < num_points; ++i)
    {
        // 3D position
        std::getline(nvm_file, nvm_line);
        std::istringstream iss_point3D(nvm_line);
        double px, py, pz, colR, colG, colB;
        iss_point3D >> px >> py >> pz;
        iss_point3D >> colR >> colG >> colB;

        pos3D.at<float>(0, 0) = px;
        pos3D.at<float>(0, 1) = py;
        pos3D.at<float>(0, 2) = pz;

        sfm->add_points_space3D(pos3D);
        //  num of views for each 3D points
        unsigned int num_views;
        iss_point3D >> num_views;

        unsigned int camID, siftID;
        float posX, posY;

        cv::Mat points;
        for (unsigned int j = 0; j < num_views; ++j)
        {
            iss_point3D >> camID >> siftID;
            iss_point3D >> posX >> posY;

            cam_IDs.push_back(camID);

            pos3D.at<float>(0, 0) = posX;
            pos3D.at<float>(0, 1) = posY;
            pos3D.at<float>(0, 2) = i + 1;

            cv::Mat subline = (cv::Mat_<float>(1, 3) << camID, posX + xsize[camID], posY + ysize[camID]);
            points.push_back(subline);

            sfm->addImagePoints(camID, pos3D);


        }

        sfm->multiPoints.push_back(points);


        for (int ii = 0; ii < cam_IDs.size(); ii++)
            for (int jj = ii + 1; jj < cam_IDs.size(); jj++)
            {
                mscores.at<int>(cam_IDs[ii], cam_IDs[jj])++;
                mscores.at<int>(cam_IDs[jj], cam_IDs[ii])++;
            }

        cam_IDs.clear();
    }


    match->addConnectScore(mscores);

    nvm_file.close();

    return 1;
}

int main(int argc, char *argv[])
{

#pragma region TCLAP cmd line trans

    TCLAP::CmdLine cmd("ELSRPP"); // introduction of the program
    TCLAP::ValueArg<std::string> inputArg("i", "input_folder", "folder containing the images", true, ".", "string");
    cmd.add(inputArg);
    TCLAP::ValueArg<std::string> nvmArg("m", "nvmfile", "nvmfile from visual sfm", true, ".", "string");
    cmd.add(nvmArg);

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

    // read .nvm of VisualSfM
    read_VisualSfM(&sfm, &match);
    std::cout << "process visual sfm in " << (float)(clock() - start) / CLOCKS_PER_SEC << "s" << std::endl;

    elsrpp(&sfm, &match, lineType, maxwidth, maxLineNum, topKArg.getValue());

    return 0;
}
