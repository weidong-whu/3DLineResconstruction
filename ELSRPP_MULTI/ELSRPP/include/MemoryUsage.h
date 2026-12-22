#pragma once

#include <iostream>
#include <mutex>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

inline void logProcessMemory(const std::string& stage)
{
    static std::mutex output_mutex;
    std::lock_guard<std::mutex> lock(output_mutex);
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(),
        reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters)))
    {
        std::cout << "[memory] " << stage
                  << " private_MiB=" << counters.PrivateUsage / (1024 * 1024)
                  << " working_set_MiB=" << counters.WorkingSetSize / (1024 * 1024)
                  << std::endl;
    }
#else
    std::cout << "[stage] " << stage << std::endl;
#endif
}
