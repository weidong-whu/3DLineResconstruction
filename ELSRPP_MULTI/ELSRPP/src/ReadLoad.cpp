#include "ReadLoad.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cwctype>
#include <cstdint>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
namespace fs = std::filesystem;
fs::path pathUnderRoot(const fs::path& root, const fs::path& relative) {
    if (relative.empty() || relative.is_absolute() || relative.has_root_name()) throw std::runtime_error("Expected relative image/cache path");
    const auto base=fs::weakly_canonical(fs::absolute(root)), target=fs::weakly_canonical(base/relative);
    auto a=base.begin(), b=target.begin();
    for (;a!=base.end();++a,++b) {
        if(b==target.end()) throw std::runtime_error("Path escapes root");
        auto x=a->native(), y=b->native();
#ifdef _WIN32
        std::transform(x.begin(),x.end(),x.begin(),::towlower); std::transform(y.begin(),y.end(),y.begin(),::towlower);
#endif
        if(x!=y) throw std::runtime_error("Path escapes root: "+relative.string());
    }
    return target;
}
void createOutputDirectory(const std::string& path) {
    fs::create_directories(path);
    if(!fs::is_directory(path)) throw std::runtime_error("Not an output directory: "+path);
}
void saveMatBinary(const std::string& filename,const cv::Mat& mat) {
    if(!mat.empty() && (mat.type()!=CV_32FC1 || mat.cols!=7 || !cv::checkRange(mat))) throw std::runtime_error("Invalid line cache matrix");
    static std::atomic<unsigned long long> sequence{0};
    const fs::path temp(filename+".tmp."+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+"."+std::to_string(++sequence));
    try {
        std::ofstream out(temp,std::ios::binary); out.exceptions(std::ios::badbit|std::ios::failbit);
        const int header[]={mat.rows,7,CV_32FC1}; out.write((const char*)header,sizeof(header));
        for(int i=0;i<mat.rows;++i) out.write((const char*)mat.ptr<float>(i),7*sizeof(float));
        out.close();
#ifdef _WIN32
        if(!MoveFileExW(temp.c_str(),fs::path(filename).c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) throw std::runtime_error("Cannot replace cache: "+filename);
#else
        fs::rename(temp,filename);
#endif
    } catch(...) { std::error_code ec; fs::remove(temp,ec); throw; }
}
cv::Mat loadMatBinary(const std::string& filename) {
    std::ifstream in(filename,std::ios::binary|std::ios::ate);
    if(!in) throw std::runtime_error("Cannot open cache: "+filename);
    const auto length=in.tellg(); int header[3]={}; in.seekg(0);
    if(!in.read((char*)header,sizeof(header))) throw std::runtime_error("Truncated cache header");
    if(header[0]<0 || header[1]!=7 || header[2]!=CV_32FC1) throw std::runtime_error("Invalid cache dimensions/type");
    const std::uint64_t bytes=std::uint64_t(header[0])*7*sizeof(float);
    if(bytes>256ULL*1024*1024 || length!=std::streamoff(sizeof(header)+bytes)) throw std::runtime_error("Invalid cache length or size limit");
    cv::Mat mat(header[0],7,CV_32FC1);
    if(bytes && !in.read((char*)mat.data,static_cast<std::streamsize>(bytes))) throw std::runtime_error("Truncated cache payload");
    if(!mat.empty() && !cv::checkRange(mat)) throw std::runtime_error("Nonfinite cache coordinates");
    return mat;
}
