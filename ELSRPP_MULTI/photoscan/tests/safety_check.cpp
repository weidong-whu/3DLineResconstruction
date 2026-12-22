#define main unusedPhotoScanEntry
#include "../main_photoscan.cpp"
#undef main
#include "LineCluster.h"
#include "ReadLoad.h"
#include <fstream>
#include <stdexcept>

cv::Mat rayInterPlane(cv::Mat, cv::Mat, cv::Mat, cv::Mat);
void bresenhamMap(int,int,int,int,int,int,int*,int);
void lineDetect_EDLine(cv::Mat,cv::Mat&,float);
static void require(bool value,const char* message) { if(!value) throw std::runtime_error(message); }
template<class F> void rejects(F fn) { bool caught=false; try {fn();} catch(const std::exception&) {caught=true;} require(caught,"Expected rejection"); }
static std::string readText(const std::filesystem::path& p) {std::ifstream f(p); return {std::istreambuf_iterator<char>(f),{}};}
int main(int argc,char** argv) {
 try {
    const auto root=std::filesystem::absolute(argc>1?argv[1]:"build/safety_check");
    std::filesystem::create_directories(root/"images/input");
    cv::imwrite((root/"outside.jpg").string(),cv::Mat::zeros(4,4,CV_8UC3));
    std::string relative;
    require(!resolveImageName((root/"images/input").string(),"../../outside.jpg",relative),"Path traversal accepted");
    rejects([&]{pathUnderRoot(root/"output","../../escape.bin");});
    require(pathUnderRoot(root/"output","safe/a.bin").filename()=="a.bin","Safe path rejected");

    const auto cache=root/"bad.bin";
    { std::ofstream f(cache,std::ios::binary); int h[]={1,7,CV_32FC1}; f.write((char*)h,sizeof(h)); }
    rejects([&]{loadMatBinary(cache.string());});
    { std::ofstream f(cache,std::ios::binary); int h[]={-1,7,CV_32FC1}; f.write((char*)h,sizeof(h)); }
    rejects([&]{loadMatBinary(cache.string());});
    cv::Mat rows(5,7,CV_32FC1); cv::randu(rows,0.,1.);
    saveMatBinary(cache.string(),rows); require(cv::norm(rows-loadMatBinary(cache.string()))==0,"Cache roundtrip changed data");
    saveMatBinary(cache.string(),rows*2); require(cv::norm(rows*2-loadMatBinary(cache.string()))==0,"Atomic replacement failed");

    IMG_INFO images; SPACE_REC tracks; PARAMS params;
    tracks.lines3D=cv::Mat::zeros(25,9,CV_32FC1); cv::Mat ids(25,1,CV_32FC1);
    for(int i=0;i<25;++i) {ids.at<float>(i)=float(i); tracks.lines3D.at<float>(i,0)=float(i); tracks.lines3D.at<float>(i,3)=float(i+1);}
    cv::Mat controls=cv::Mat::zeros(5,7,CV_32FC1),planes=cv::Mat::zeros(5,9,CV_32FC1);
    for(int i=0;i<5;++i) {controls.at<float>(i,1)=float(i);controls.at<float>(i,4)=float(i);controls.at<float>(i,5)=1; planes.at<float>(i,0)=float(i);planes.at<float>(i,3)=float(i+1);planes.at<float>(i,6)=1;}
    require(lineGrow1(images,tracks,controls,ids,params).rows==25,"Small control set failed");
    require(lineGrow2(images,tracks,planes,ids,params).rows==25,"Small plane set failed");
    require(lineGrow1(images,tracks,cv::Mat(),ids,params).rows==25,"Empty control set failed");
    require(lineGrow2(images,tracks,cv::Mat(),ids,params).rows==25,"Empty plane set failed");
    cv::Mat few=cv::Mat::zeros(5,7,CV_32FC1);
    for(int i=0;i<5;++i) {few.at<float>(i,1)=float(i);few.at<float>(i,4)=float(i)+float(std::cos(i*.4));few.at<float>(i,5)=float(std::sin(i*.4));}
    require(multiReconstruction(few,images,tracks,params).rows==5,"Small final reconstruction failed");
    require(multiReconstruction(cv::Mat(),images,tracks,params).empty(),"Empty final reconstruction failed");
    cv::Mat normal=(cv::Mat_<float>(3,1)<<1,0,0),point=(cv::Mat_<float>(1,3)<<-1,0,0),origin=cv::Mat::zeros(1,3,CV_32FC1);
    auto intersection=rayInterPlane((cv::Mat_<float>(1,3)<<1,1,1),origin,normal,point);
    require(cv::checkRange(intersection) && cv::norm(intersection-cv::Scalar(-1))<1e-6,"Vertical plane intersection failed");
    require(!cv::checkRange(rayInterPlane((cv::Mat_<float>(1,3)<<0,1,0),origin,normal,point)),"Parallel ray not rejected");

    MatchManager match; cv::Mat scores=(cv::Mat_<int>(2,2)<<0,70000,70000,0); match.addConnectScore(scores); match.initializeM(10,50);
    int score=0;match.image2imageScore(0,1,score); require(score==70000 && match.matchSize()==1,"32-bit connectivity failed");
    int pixel[8]={}; bresenhamMap(0,0,7,0,1,8,pixel,70000);require(pixel[3]==70000,"32-bit line map truncated");
    SFM_INFO sfm; ARR_INFO statistics; IMG_INFO cameras;
    sfm.pairID=cv::Mat(32768,2,CV_32FC1,cv::Scalar(1)); sfm.pairID.col(1)=2;
    for(int i=0;i<3;++i) {cv::Mat p=cv::Mat::eye(3,4,CV_32FC1);cv::Mat c=cv::Mat::zeros(1,3,CV_32FC1); if(i) {c.at<float>(i-1)=1;p.at<float>(i-1,3)=-1;} cameras.cameras.push_back(p);cameras.centers.push_back(c);}
    cv::Mat obs=(cv::Mat_<float>(3,3)<<0,0,0,1,-.2,0,2,.03,-.15);
    normalBuild({obs},sfm,cameras,statistics);
    require(cv::norm(statistics.meanArr.at<cv::Vec3f>(32767,2))>1e-6,"32-bit pair row failed");

    cv::Mat synthetic=cv::Mat::zeros(512,512,CV_8UC1); cv::rectangle(synthetic,{40,40},{450,450},cv::Scalar(255),3); cv::line(synthetic,{60,80},{420,390},cv::Scalar(255),3); cv::GaussianBlur(synthetic,synthetic,{5,5},1.0);
    cv::Mat a,b; lineDetect_EDLine(synthetic.clone(),a,1);lineDetect_EDLine(synthetic.clone(),b,.5f);
    require(!a.empty() && a.size()==b.size() && cv::norm(a*2-b)<1e-3,"EDLine coordinates not restored");
    const auto image=root/"images/input/blank.jpg";cv::imwrite(image.string(),cv::Mat::zeros(64,64,CV_8UC3));
    SfMManager manager("test.nvm",(root/"images/input").string(),(root/"cache").string()); manager.addImageNames("blank.jpg"); manager.iniImageSize();
    processImage(&manager,0,INTERSECT_COS,INTERSECT_DIS,SUPPORT_POINT_NUM,64,"lsd",10);
    const auto meta=root/"cache/lsd/blank.jpg.bin.meta";const auto first=readText(meta);
    processImage(&manager,0,INTERSECT_COS,INTERSECT_DIS,SUPPORT_POINT_NUM,64,"lsd",10);require(first==readText(meta),"Cache hit changed signature");
    processImage(&manager,0,INTERSECT_COS,INTERSECT_DIS,SUPPORT_POINT_NUM,64,"lsd",11);require(first!=readText(meta),"Parameter change reused cache");
    const auto second=readText(meta);cv::imwrite(image.string(),cv::Mat::zeros(80,80,CV_8UC3));
    processImage(&manager,0,INTERSECT_COS,INTERSECT_DIS,SUPPORT_POINT_NUM,64,"lsd",11);require(second!=readText(meta),"Image change reused cache");
    std::cout<<"PASS: path containment, cache validation/replacement/invalidation, small/empty KNN, vertical/parallel planes, 32-bit indices, EDLine scaling\n";
    return 0;
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
