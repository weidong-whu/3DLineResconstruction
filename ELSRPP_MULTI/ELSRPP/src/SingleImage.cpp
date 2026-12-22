#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cstdint>
#include <iostream>
#include <memory>
#include <set>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/opencv.hpp>

#include "BasicMath.h"
#include "GeomFilter.h"
#include "Parameters.h"
#include "sfm_analysis.h"
#include "SingleImage.h"

#include "line_detector/ag3line/ag3line_go.h"

#include "line_detector/EDLineDetector.h"

#include "ReadLoad.h"

using namespace cv;
using namespace std;

static void ang_grad_simple(const Mat &im, Mat &grad, Mat &ang)
{
    // calculate the grad and angle data
    // define the x and y direction kernal
    int rsize = im.rows, colsize = im.cols;
    float dx[] = {-1, 1, -1, 1};
    float dy[] = {-1, -1, 1, 1};
    Mat mdx = Mat(2, 2, CV_32FC1, dx);
    Mat mdy = Mat(2, 2, CV_32FC1, dy);

    Mat gx, gy;
    filter2D(im, gx, im.depth(), mdx);
    filter2D(im, gy, im.depth(), mdy);

    grad = Mat::zeros(rsize, colsize, CV_32FC1);
    ang = Mat::zeros(rsize, colsize, CV_32FC1);

    // access each pixel to calculate the angle
    float *ptrdx = (float *)gx.data;
    float *ptrdy = (float *)gy.data;
    float *ptrgrad = (float *)grad.data;
    float *ptrang = (float *)ang.data;
    float vdx, vdy, vgrad;
    for (int i = 0; i < rsize; i++)
    {
        for (int j = 0; j < colsize; j++)
        {
            vdx = *(ptrdx++);
            vdy = *(ptrdy++);
            vgrad = vdx * vdx + vdy * vdy;

            *(ptrgrad++) = std::sqrt(vgrad);

            //*(ptrang++)=cv::fastAtan2(vdy,vdx);
            *(ptrang++) = std::atan2(vdy, vdx);
            // cout<<std::atan2(vdy,vdx)<<" "<<atan2approx(vdy,vdx)<<endl;;
            // getchar();
        }
    }
}

float clockwise_angle(float *v1, float *v2)
{
    float x1, y1, x2, y2, dot, det, theta;
    x1 = v1[0];
    y1 = v1[1];

    x2 = v2[0];
    y2 = v2[1];

    dot = x1 * x2 + y1 * y2;
    det = x1 * y2 - y1 * x2;

    theta = std::atan2(det, dot);

    if (theta < 0)
        theta = 2 * 3.14 + theta;

    return theta;
}

bool line_direction_change(int x1, int y1, int const x2, int const y2, int imr, int imc, Mat direction)
{

    float v1[2], v2[2];

    std::vector<int> xx;
    std::vector<int> yy;
    Bresenham(x1, y1, x2, y2, xx, yy);

    std::vector<float> node_direction(xx.size());
    float line_grad_direction = 0.0;

    float sumdx = 0, sumdy = 0;
    for (int i = 0; i < xx.size(); i++)
    {

        if (xx[i] < 0 || xx[i] >= imc || yy[i] < 0 || yy[i] >= imr)
            continue;
        sumdx += cos(direction.at<float>(yy[i], xx[i]));
        sumdy += sin(direction.at<float>(yy[i], xx[i]));
    }

    v1[0] = sumdx;
    v1[1] = sumdy;

    v2[0] = x2 - x1;
    v2[1] = y2 - y1;

    float angdiff = clockwise_angle(v1, v2);

    if (angdiff < 3.14)
    {
        return true;
    }
    return false;
}

void allignLineSegments(cv::Mat *lines, cv::Mat &img_float)
{

    Mat direction, grad;
    // get_img_direction(img_float, direction);
    ang_grad_simple(img_float, grad, direction);
    int true_count = 0;
    float x1, y1, x2, y2;
    for (int i = 0; i < lines->rows; i++)
    {

        x1 = lines->at<float>(i, 0);
        y1 = lines->at<float>(i, 1);

        x2 = lines->at<float>(i, 2);
        y2 = lines->at<float>(i, 3);

        bool change = line_direction_change(x1, y1, x2, y2, img_float.rows, img_float.cols, direction);
        if (!change)
        {

            lines->at<float>(i, 0) = x2;
            lines->at<float>(i, 1) = y2;

            lines->at<float>(i, 2) = x1;
            lines->at<float>(i, 3) = y1;

            true_count += 1;
        }
    }
    // cout << true_count;
}

// using namespace cv::ximgproc;

namespace {
struct UniquePointKnnIndex
{
    cv::Mat uniquePoints;
    std::vector<int> uniqueIds;
    std::unique_ptr<cv::flann::Index> flannIndex;
    bool useLinearFallback = false;

    bool build(const cv::Mat &keyPoints, const cv::Mat &keyPoints_ind, int k)
    {
        if (keyPoints.empty() || keyPoints_ind.empty() || k <= 0 || keyPoints.rows < k ||
            keyPoints.type() != CV_32FC1)
            return false;

        std::vector<cv::Vec2f> pts;
        pts.reserve(keyPoints.rows);
        uniqueIds.clear();
        uniqueIds.reserve(keyPoints.rows);
        std::set<std::pair<float, float>> seen;
        for (int row = 0; row < keyPoints.rows; ++row)
        {
            const float x = keyPoints.at<float>(row, 0);
            const float y = keyPoints.at<float>(row, 1);
            if (!std::isfinite(x) || !std::isfinite(y) || !seen.insert({x, y}).second)
                continue;
            pts.emplace_back(x, y);
            uniqueIds.push_back(static_cast<int>(keyPoints_ind.at<float>(row, 0)) - 1);
        }
        if (static_cast<int>(pts.size()) < k)
            return false;

        uniquePoints = cv::Mat(static_cast<int>(pts.size()), 2, CV_32FC1, pts.data()).clone();
        try
        {
            flannIndex = std::make_unique<cv::flann::Index>(uniquePoints, cv::flann::KDTreeIndexParams());
            useLinearFallback = false;
        }
        catch (const cv::Exception &)
        {
            flannIndex = std::make_unique<cv::flann::Index>(uniquePoints, cv::flann::LinearIndexParams());
            useLinearFallback = true;
        }
        return true;
    }

    void query(const cv::Mat &queryPoints, int k, cv::Mat *queryRes)
    {
        cv::Mat indices, dists;
        if (!useLinearFallback)
        {
            try
            {
                flannIndex->knnSearch(queryPoints, indices, dists, k, cv::flann::SearchParams(128));
            }
            catch (const cv::Exception &)
            {
                flannIndex = std::make_unique<cv::flann::Index>(uniquePoints, cv::flann::LinearIndexParams());
                useLinearFallback = true;
                flannIndex->knnSearch(queryPoints, indices, dists, k, cv::flann::SearchParams());
            }
        }
        else
        {
            flannIndex->knnSearch(queryPoints, indices, dists, k, cv::flann::SearchParams());
        }

        *queryRes = cv::Mat(queryPoints.rows, k, CV_32SC1);
        int *queryRes_ptr = (int *)(*queryRes).data;
        const int *idx_ptr = (const int *)indices.data;
        const int total = queryPoints.rows * k;
        for (int n = 0; n < total; ++n)
            queryRes_ptr[n] = uniqueIds[idx_ptr[n]];
    }
};
} // namespace

bool points_knn(cv::Mat queryPoints, cv::Mat keyPoints, cv::Mat keyPoints_ind, int k, cv::Mat *queryRes)
{
    if (queryPoints.empty() || queryPoints.type() != CV_32FC1)
        return false;
    UniquePointKnnIndex index;
    if (!index.build(keyPoints, keyPoints_ind, k))
        return false;
    index.query(queryPoints, k, queryRes);
    return true;
}

void maxMinPt(int feature_size, int support_num, float *spacepoints, int *inter_knn, float *CM, float *out_range)
{
    std::vector<float> depths;
    depths.reserve(support_num);
    for (int i = 0; i < feature_size; i++)
    {
        depths.clear();
        const int ind = i * support_num;
        for (int j = 0; j < support_num; j++)
        {
            const int indpt3 = inter_knn[ind + j] * 3;
            const float w = CM[11] + CM[8] * spacepoints[indpt3] + CM[9] * spacepoints[indpt3 + 1] +
                            CM[10] * spacepoints[indpt3 + 2];
            if (std::isfinite(w) && w > 1e-4f)
                depths.push_back(w);
        }

        if (depths.empty())
        {
            out_range[i * 2] = 99999.0f;
            out_range[i * 2 + 1] = 0.0f;
            continue;
        }

        std::sort(depths.begin(), depths.end());
        const int n = static_cast<int>(depths.size());
        if (n >= 8)
        {
            const int trim = std::min(3, n / 4);
            const float dLo = depths[trim];
            const float dHi = depths[n - 1 - trim];
            out_range[i * 2] = std::max(1e-3f, 0.92f * dLo);
            out_range[i * 2 + 1] = 1.08f * dHi;
        }
        else if (n >= 6)
        {
            const int trim = 1;
            const float dLo = depths[trim];
            const float dHi = depths[n - 1 - trim];
            out_range[i * 2] = std::max(1e-3f, 0.92f * dLo);
            out_range[i * 2 + 1] = 1.08f * dHi;
        }
        else
        {
            out_range[i * 2] = depths.front();
            out_range[i * 2 + 1] = depths.back();
        }
    }
}

void maxMinPtPlane(int feature_size, int support_num, const float *query_xy, int query_stride,
                   const float *spacepoints, const int *inter_knn, const float *CM,
                   float *out_range, float *out_surface, float max_img_dim)
{
    for (int i = 0; i < feature_size; ++i)
    {
        const float qx = query_xy[i * query_stride];
        const float qy = query_xy[i * query_stride + 1];
        const LocalDepthPlaneResult res = computeLocalPlaneDepthRange(
            qx, qy, support_num, spacepoints, inter_knn + i * support_num, CM, max_img_dim);
        out_range[i * 2] = res.minDepth;
        out_range[i * 2 + 1] = res.maxDepth;
        if (out_surface != nullptr)
        {
            out_surface[i * 3 + 0] = res.predDepth;
            out_surface[i * 3 + 1] = res.planeMad;
            out_surface[i * 3 + 2] = res.isSmooth;
        }
    }
}

void dect_ag3_lines(cv::Mat img, cv::Mat &lines_Mf_, float scale)
{
    std::vector<lineag> lines;

    ag3line(img, lines, true);
    int line_num = lines.size();
    // note -1 is minored for iteration
    // add the lines to opencv Mat
    cv::Mat lines_Mf = cv::Mat(line_num, 7, CV_32FC1);
    float *lines_Mf_ptr = (float *)lines_Mf.data - 1;
    // note -1 is minored for iteration
    float x1, y1, x2, y2, cx, cy, length;
    for (int j = 0; j < line_num; j++)
    {
        x1 = lines[j].x1 / scale;
        y1 = lines[j].y1 / scale;
        x2 = lines[j].x2 / scale;
        y2 = lines[j].y2 / scale;
        cx = (x2 + x1) / 2;
        cy = (y2 + y1) / 2;

        length = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
        length = std::sqrt(length);

        *(++lines_Mf_ptr) = x1;
        *(++lines_Mf_ptr) = y1;
        *(++lines_Mf_ptr) = x2;
        *(++lines_Mf_ptr) = y2;
        *(++lines_Mf_ptr) = cx;
        *(++lines_Mf_ptr) = cy;
        *(++lines_Mf_ptr) = length;
    }
    lines_Mf.copyTo(lines_Mf_);
}

void dect_opencv_lines(cv::Mat img, cv::Mat &lines_Mf_, float scale, int maxLineNum)
{
    cv::Ptr<cv::LineSegmentDetector> ls = cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
    // cv::Mat gray_mat;
    // cv::cvtColor(img, gray_mat, cv::COLOR_BGR2GRAY);
    std::vector<cv::Vec4f> lines_std;
    ls->detect(img, lines_std);
    float x1, y1, x2, y2, cx, cy, length;
    cv::Mat lines_Mf = cv::Mat(lines_std.size(), 7, CV_32FC1);
    float *lines_Mf_ptr = (float *)lines_Mf.data - 1;

    for (int i = 0; i < lines_std.size(); i++)
    {
        x1 = lines_std[i][0] / scale;
        y1 = lines_std[i][1] / scale;
        x2 = lines_std[i][2] / scale;
        y2 = lines_std[i][3] / scale;

        cx = (x1 + x2) / 2.0;
        cy = (y1 + y2) / 2.0;
        length = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
        length = std::sqrt(length);

        *(++lines_Mf_ptr) = x1;
        *(++lines_Mf_ptr) = y1;
        *(++lines_Mf_ptr) = x2;
        *(++lines_Mf_ptr) = y2;
        *(++lines_Mf_ptr) = cx;
        *(++lines_Mf_ptr) = cy;
        *(++lines_Mf_ptr) = length;
    }

    if (lines_Mf.rows < maxLineNum)
    {
        lines_Mf.copyTo(lines_Mf_);
        return;
    }

    cv::Mat order;
    cv::sortIdx(lines_Mf.colRange(6, 7), order, cv::SORT_DESCENDING + cv::SORT_EVERY_COLUMN);

    for (int i = 0; i < maxLineNum; i++)
    {
        lines_Mf_.push_back(lines_Mf.row(order.at<int>(i, 0)));
    }
}

// EDLine
void lineDetect_EDLine(cv::Mat in_img, cv::Mat &lines_Mf_, float scale)
{
    EDLineDetector edlined;

    edlined.EDline(in_img, true);
    edlined.lineEndpoints_;

    float x1, y1, x2, y2, cx, cy, length;
    cv::Mat lines_Mf = cv::Mat(edlined.lineEndpoints_.size(), 7, CV_32FC1);
    float *lines_Mf_ptr = (float *)lines_Mf.data - 1;
    for (int i = 0; i < edlined.lineEndpoints_.size(); i++)
    {
        x1 = edlined.lineEndpoints_[i][0] / scale;
        y1 = edlined.lineEndpoints_[i][1] / scale;
        x2 = edlined.lineEndpoints_[i][2] / scale;
        y2 = edlined.lineEndpoints_[i][3] / scale;

        cx = (x1 + x2) / 2.0;
        cy = (y1 + y2) / 2.0;
        length = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
        length = std::sqrt(length);

        *(++lines_Mf_ptr) = x1;
        *(++lines_Mf_ptr) = y1;
        *(++lines_Mf_ptr) = x2;
        *(++lines_Mf_ptr) = y2;
        *(++lines_Mf_ptr) = cx;
        *(++lines_Mf_ptr) = cy;
        *(++lines_Mf_ptr) = length;
    }
    lines_Mf.copyTo(lines_Mf_);
}


namespace {
std::uint64_t lineCacheHash(const cv::Mat& lines) {
    std::uint64_t hash=14695981039346656037ULL;
    for(int r=0;r<lines.rows;++r) for(std::size_t j=0;j<7*sizeof(float);++j) {
        hash ^= lines.ptr<unsigned char>(r)[j]; hash *= 1099511628211ULL;
    }
    return hash;
}
std::string lineCacheSignature(const std::filesystem::path& image,const std::string& detector,int maxwidth,int maxlines) {
    std::ostringstream out;
    out << "line_cache_v3 " << std::quoted(std::filesystem::weakly_canonical(image).string()) << ' '
        << std::filesystem::file_size(image) << ' ' << std::filesystem::last_write_time(image).time_since_epoch().count()
        << ' ' << detector << ' ' << maxwidth << ' ' << maxlines << ' ' << CV_VERSION;
    return out.str();
}
}

int processImage(SfMManager *sfm, int img_ind, float costhre, float dist, int inter_support_num, int maxwidth,
                 std::string lineType, int maxlineNum)
{

    // 1 read images
    std::string image_name = sfm->iImageNames(img_ind);
    std::string input_folder = sfm->inputFolder();

    const auto imagePath = pathUnderRoot(input_folder, image_name);
    const auto cachePath = pathUnderRoot(sfm->outFolder, std::filesystem::path(lineType) / (image_name + ".bin"));
    const std::string lineFile = cachePath.string();
    std::filesystem::create_directories(cachePath.parent_path());
    int imageWidth=0,imageHeight=0,imageChannels=0;
    if (!get_image_size_without_decode_image(imagePath.string().c_str(), &imageWidth, &imageHeight, &imageChannels) || imageWidth<=0 || imageHeight<=0)
        throw std::runtime_error("Cannot read image dimensions: " + imagePath.string());
    sfm->addImSize(imageHeight,imageWidth,img_ind);
    const std::string signature = lineCacheSignature(imagePath, lineType, maxwidth, maxlineNum);
    cv::Mat lines_Mf;
    bool cacheValid = false;
    try {
        std::ifstream meta(lineFile + ".meta"); std::string stored; std::uint64_t checksum=0;
        if (std::getline(meta, stored) && stored == signature && (meta >> checksum)) {
            lines_Mf = loadMatBinary(lineFile);
            if (lines_Mf.rows > maxlineNum) throw std::runtime_error("Cache exceeds requested line limit");
            for (int row=0;row<lines_Mf.rows;++row) {
                const float* p=lines_Mf.ptr<float>(row);
                if(p[0]<-16 || p[2]<-16 || p[0]>imageWidth+16.0 || p[2]>imageWidth+16.0 ||
                   p[1]<-16 || p[3]<-16 || p[1]>imageHeight+16.0 || p[3]>imageHeight+16.0)
                    throw std::runtime_error("Cache coordinates disagree with image dimensions");
            }
            cacheValid = lineCacheHash(lines_Mf) == checksum;
        }
    } catch (const std::exception&) { cacheValid = false; }
    if (!cacheValid)
    {
        cv::Mat img = cv::imread(imagePath.string(), cv::IMREAD_GRAYSCALE | cv::IMREAD_IGNORE_ORIENTATION);
        if (img.empty()) throw std::runtime_error("Cannot decode image: " + imagePath.string());
        // check image size
        int max_dim = std::max(img.rows, img.cols);
        sfm->addImSize(img.rows, img.cols, img_ind);

        cv::Mat imgResized;
        float scale;

        if (maxwidth > 0 && max_dim > maxwidth)
        {
            // rescale
            scale = float(maxwidth) / float(max_dim);
            cv::resize(img, imgResized, cv::Size(), scale, scale);
        }
        else
        {
            imgResized = img;
            scale = 1; // for LSD
        }

        if (lineType == "lsd")
        {
            dect_opencv_lines(imgResized, lines_Mf, scale, maxlineNum);
        }
        else if (lineType == "ag3line")
        {
            dect_ag3_lines(imgResized, lines_Mf, scale);
            cv::Mat img_float;
            img.convertTo(img_float, CV_32FC1);
            allignLineSegments(&lines_Mf, img_float);
        }
        else if (lineType == "edline")
        {
            lineDetect_EDLine(imgResized, lines_Mf, scale);
            printf("\n image line size: %d \n", lines_Mf.rows);
            cv::Mat img_float;
            img.convertTo(img_float, CV_32FC1);
            allignLineSegments(&lines_Mf, img_float);
        }

        if (!lines_Mf.empty() && (lines_Mf.type()!=CV_32FC1 || lines_Mf.cols!=7 || !cv::checkRange(lines_Mf)))
            throw std::runtime_error("Invalid detected lines");
        if (lines_Mf.rows > maxlineNum) {
            cv::Mat order, limited; cv::sortIdx(lines_Mf.col(6), order, cv::SORT_DESCENDING | cv::SORT_EVERY_COLUMN);
            for (int i=0;i<maxlineNum;++i) limited.push_back(lines_Mf.row(order.at<int>(i)));
            lines_Mf=limited;
        }
        saveMatBinary(lineFile, lines_Mf);
        // Payload checksum makes a torn sidecar update invalidate the cache.
        std::ofstream meta(lineFile + ".meta", std::ios::trunc);
        meta.exceptions(std::ios::badbit | std::ios::failbit);
        meta << signature << '\n' << lineCacheHash(lines_Mf) << '\n';
        meta.close();
    }

    if (sfm->hasCameraCalibration(img_ind) && !lines_Mf.empty())
    {
        cv::Mat rectLines;
        undistortImageLines(lines_Mf, sfm->cameraCalibration(img_ind), rectLines);
        lines_Mf = std::move(rectLines);
        if (lines_Mf.rows > maxlineNum)
        {
            cv::Mat order, limited;
            cv::sortIdx(lines_Mf.col(6), order, cv::SORT_DESCENDING | cv::SORT_EVERY_COLUMN);
            for (int i = 0; i < maxlineNum; ++i)
                limited.push_back(lines_Mf.row(order.at<int>(i)));
            lines_Mf = std::move(limited);
        }
    }

    if (lines_Mf.rows < 5)
        return 0;

    // 3 detect intersection
    cv::Mat inter_lines_Mf;
    cv::Mat parra_lines_Mf;

    parallel_2lines((float *)lines_Mf.data, lines_Mf.rows, 0.9962, 5, 20, parra_lines_Mf);

    parra_lines_Mf.copyTo(*(sfm->iParraLines(img_ind)));

    callCrossPt(&inter_lines_Mf, (float *)lines_Mf.data, lines_Mf.rows, costhre, dist);

    if (inter_lines_Mf.rows < 5)
    {
        lines_Mf.copyTo(*(sfm->iImageLines(img_ind)));
        return 0;
    }

    // 4 load points and query knn points for intersections
    cv::Mat pt2 = *(sfm->iImagePointsPtr(img_ind));
    if (pt2.rows <= SUPPORT_POINT_NUM)
        return 0;

    // printf("points: %d\n", pt2.rows);
    cv::Mat pt2_Mf = pt2.colRange(0, 2);
    cv::Mat pt2_idpt3__Mf = pt2.colRange(2, 3);

    if (sfm->sfmType == "vsfm")
    {
        int imr_2, imc_2;
        sfm->iImSize(img_ind, imr_2, imc_2);

        for (int i = 0; i < pt2_Mf.rows; i++)
        {
            pt2_Mf.at<float>(i, 0) = pt2_Mf.at<float>(i, 0) + imc_2 / 2.0;
            pt2_Mf.at<float>(i, 1) = pt2_Mf.at<float>(i, 1) + imr_2 / 2.0;
        }
    }

    cv::Mat inter_knn_Mi, line_knn_Mi_1, line_knn_Mi_2, linemid_knn;

    UniquePointKnnIndex knnIndex;
    if (!knnIndex.build(pt2_Mf, pt2_idpt3__Mf, SUPPORT_POINT_NUM))
        return 0;

    if (inter_lines_Mf.empty() || lines_Mf.empty())
        return 0;

    knnIndex.query(inter_lines_Mf.colRange(2, 4).clone(), SUPPORT_POINT_NUM, &inter_knn_Mi);
    knnIndex.query(lines_Mf.colRange(0, 2).clone(), SUPPORT_POINT_NUM, &line_knn_Mi_1);
    knnIndex.query(lines_Mf.colRange(2, 4).clone(), SUPPORT_POINT_NUM, &line_knn_Mi_2);
    knnIndex.query(lines_Mf.colRange(4, 6).clone(), SUPPORT_POINT_NUM, &linemid_knn);

    sfm->setImageLineSize(lines_Mf.rows, img_ind);
    // 5 compute the point depth for line and inter
    // 5.1 calculate cameras
    // sfm->addCameraBySize(img.rows, img.cols, img_ind);

    cv::Mat inter_xy = inter_lines_Mf.colRange(2, 4).clone();
    cv::Mat line_ep1_xy = lines_Mf.colRange(0, 2).clone();
    cv::Mat line_ep2_xy = lines_Mf.colRange(2, 4).clone();
    cv::Mat line_mid_xy = lines_Mf.colRange(4, 6).clone();

    int imr_sz = 0, imc_sz = 0;
    sfm->iImSize(img_ind, imr_sz, imc_sz);
    const float maxImgDim = static_cast<float>(std::max(imr_sz, imc_sz));

    cv::Mat inter_max_min = cv::Mat(inter_lines_Mf.rows, 2, CV_32FC1);
    maxMinPtPlane(inter_lines_Mf.rows, inter_knn_Mi.cols, (const float *)inter_xy.data, 2,
                  sfm->points3D_ptr(), (const int *)inter_knn_Mi.data,
                  sfm->iCameraMatPtr(img_ind), (float *)inter_max_min.data, nullptr, maxImgDim);

    cv::Mat line_max_min_1 = cv::Mat(lines_Mf.rows, 2, CV_32FC1);
    cv::Mat line_max_min_2 = cv::Mat(lines_Mf.rows, 2, CV_32FC1);
    cv::Mat line_mid_range = cv::Mat(lines_Mf.rows, 2, CV_32FC1);
    cv::Mat line_mid_surface = cv::Mat(lines_Mf.rows, 3, CV_32FC1);

    maxMinPtPlane(lines_Mf.rows, line_knn_Mi_1.cols, (const float *)line_ep1_xy.data, 2,
                  sfm->points3D_ptr(), (const int *)line_knn_Mi_1.data,
                  sfm->iCameraMatPtr(img_ind), (float *)line_max_min_1.data, nullptr, maxImgDim);

    maxMinPtPlane(lines_Mf.rows, line_knn_Mi_2.cols, (const float *)line_ep2_xy.data, 2,
                  sfm->points3D_ptr(), (const int *)line_knn_Mi_2.data,
                  sfm->iCameraMatPtr(img_ind), (float *)line_max_min_2.data, nullptr, maxImgDim);

    maxMinPtPlane(lines_Mf.rows, linemid_knn.cols, (const float *)line_mid_xy.data, 2,
                  sfm->points3D_ptr(), (const int *)linemid_knn.data,
                  sfm->iCameraMatPtr(img_ind), (float *)line_mid_range.data,
                  (float *)line_mid_surface.data, maxImgDim);

    cv::Mat line_meta;
    std::vector<cv::Mat> line_cols = {lines_Mf, line_max_min_1, line_max_min_2, line_mid_surface};
    cv::hconcat(line_cols, line_meta);
    *(sfm->iImageLines(img_ind)) = std::move(line_meta);
    cv::Mat inter_ranges;
    hconcat(inter_lines_Mf, inter_max_min, *(sfm->iJunctionLines(img_ind)));

    std::cout << "\n" << sfm->camsNumber() - img_ind << " images to process\n";

    return 1;
}
