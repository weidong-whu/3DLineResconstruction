#include "callELSRPP.h"
#include "MemoryUsage.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
int resolveEffectiveThreads(int requestedThreads)
{
    int n = requestedThreads;
    if (n <= 0)
    {
        if (const char* env = std::getenv("OMP_NUM_THREADS"))
        {
            const int parsed = std::atoi(env);
            if (parsed > 0)
                n = parsed;
        }
    }
    if (n <= 0)
    {
#ifdef _OPENMP
        n = omp_get_max_threads();
#else
        n = 1;
#endif
    }
    return n > 0 ? n : 1;
}

void enforceOmpThreads(int n)
{
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(n);
#else
    (void)n;
#endif
}
} // namespace

void elsrpp(SfMManager *sfm, MatchManager *match, std::string lineType, int maxwidth, int maxLineNum, int topK, int numThreads)
{
    if (lineType!="lsd" && lineType!="ag3line" && lineType!="edline") throw std::invalid_argument("Unknown line detector");
    if (maxLineNum<=0 || maxwidth<0) throw std::invalid_argument("Invalid line/image limits");
    if (topK <= 0) throw std::invalid_argument("--top-k must be a positive integer");
    createOutputDirectory((std::filesystem::path(sfm->outFolder) / lineType).string());

    // Prevent OpenCV internal thread pool from fighting or resetting OpenMP worker counts.
    cv::setNumThreads(1);
    const int effectiveThreads = resolveEffectiveThreads(numThreads);
    enforceOmpThreads(effectiveThreads);

    int activeThreads = 1;
    int maxThreads = 1;
    int numProcs = 1;
#ifdef _OPENMP
    maxThreads = omp_get_max_threads();
    numProcs = omp_get_num_procs();
#pragma omp parallel num_threads(effectiveThreads)
    {
#pragma omp single
        activeThreads = omp_get_num_threads();
    }
#endif
    std::cout << "[OpenMP] requested=" << effectiveThreads
              << " active_threads=" << activeThreads
              << " max_threads=" << maxThreads
              << " num_procs=" << numProcs
              << " cv_threads=" << cv::getNumThreads() << std::endl;

    std::cout << "Reconstruction mode: full (clustering enabled)" << std::endl;
    std::cout << "Pair matching top-k: " << topK << std::endl;
    logProcessMemory("start");

    std::atomic<bool> imageFailed{false};
    std::string imageFailure;
    // Process single images in multiple threads.
    enforceOmpThreads(effectiveThreads);
    const int numCams = sfm->camsNumber();
    auto tStart = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1) num_threads(effectiveThreads)
    for (int i = 0; i < numCams; i++)
    {
        if (imageFailed.load()) continue;
        try { processImage(sfm, i, INTERSECT_COS, INTERSECT_DIS, SUPPORT_POINT_NUM, maxwidth, lineType, maxLineNum); }
        catch (const std::exception& error) {
#pragma omp critical(image_failure)
            { if (!imageFailed.load()) imageFailure=error.what(); imageFailed.store(true); }
        }
    }
    if (imageFailed.load()) throw std::runtime_error(imageFailure);

    match->initializeM(sfm->knn_image, sfm->conectionNum);

    std::cout << "processImage sfm in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count()
              << "s" << std::endl;
    logProcessMemory("image processing complete");

    enforceOmpThreads(effectiveThreads);
    const int numPairs = match->matchSize();
    tStart = std::chrono::steady_clock::now();
    std::atomic<int> completed{0};
    std::atomic<bool> failed{false};
    std::string failure;
#pragma omp parallel for schedule(dynamic, 1) num_threads(effectiveThreads)
    for (int matchID = 0; matchID < numPairs; matchID++)
    {
        if (failed.load()) continue;
        try
        {
            matchPair(sfm, match, matchID, POINT_LINE_DIS, LINE_LINE_ANG, topK);
            const int count = ++completed;
            if (count % 50 == 0 || count == numPairs)
                logProcessMemory("matched pairs " + std::to_string(count) + "/" + std::to_string(numPairs));
        }
        catch (const std::exception& e)
        {
#pragma omp critical(match_failure)
            {
                if (!failed.load()) failure = "Pair " + std::to_string(matchID) + ": " + e.what();
                failed.store(true);
            }
        }
    }
    if (failed.load()) throw std::runtime_error(failure);

    std::size_t hypotheses = 0;
    for (int pair = 0; pair < numPairs; ++pair)
        hypotheses += match->matcheArrPtr(pair)->rows;
    std::cout << "Pair matching hypotheses: " << hypotheses << std::endl;
    std::cout << "matchPair in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count()
              << "s" << std::endl;

    enforceOmpThreads(effectiveThreads);
    tStart = std::chrono::steady_clock::now();
    MergeProcess mp(sfm, match);
    mp.beginSweep();

    std::cout << "sweep in in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count()
              << "s" << std::endl;
    logProcessMemory("sweep complete");

    // Line Cluster
    enforceOmpThreads(effectiveThreads);
    tStart = std::chrono::steady_clock::now();
    lineCluster(sfm, &mp);

    std::cout << "line cluster in in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count()
              << "s" << std::endl;
    logProcessMemory("reconstruction complete");
}
