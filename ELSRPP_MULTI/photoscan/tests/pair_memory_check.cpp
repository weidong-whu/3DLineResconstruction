// Reuse the production NVM reader to exercise a small range of real image pairs.
#define main unusedProductionMain
#include "../main_photoscan.cpp"
#undef main
#include "MemoryUsage.h"
#include <set>

int main(int argc, char** argv)
{
    std::cout << std::unitbuf;
    if (argc != 6) { std::cerr << "usage: PairMemoryCheck images nvm output_cache first_pair last_pair\n"; return 1; }
    try
    {
        cv::setNumThreads(1);
        SfMManager sfm(argv[2],argv[1],argv[3]);
        MatchManager match;
        if (read_PhotoScan(&sfm,&match)<0) return 1;
        logProcessMemory("NVM loaded");
        match.initializeM(sfm.knn_image,sfm.conectionNum);
        createOutputDirectory((std::filesystem::path(sfm.outFolder) / "lsd").string());
        std::set<int> ready;
        for (int pair=std::stoi(argv[4]); pair<=std::stoi(argv[5]) && pair<match.matchSize(); ++pair)
        {
            int a,b; match.iPairIndex(pair,a,b);
            for (int id : {a,b}) if (ready.insert(id).second)
                processImage(&sfm,id,INTERSECT_COS,INTERSECT_DIS,SUPPORT_POINT_NUM,99999,"lsd",10000);
            logProcessMemory("before pair "+std::to_string(pair));
            matchPair(&sfm,&match,pair,POINT_LINE_DIS,LINE_LINE_ANG);
            std::cout << "Pair " << pair << " matched_lines=" << match.matcheArrPtr(pair)->rows << std::endl;
            logProcessMemory("after pair "+std::to_string(pair));
        }
        std::cout<<"PASS: real-data pair memory check\n";
        return 0;
    }
    catch (const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
