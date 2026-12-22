#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

namespace {

struct LineSeg {
    double p1[3];
    double p2[3];
    double mid[3];
    double u[3];
    double len;
    int32_t obs;
    int32_t block_idx;
    int32_t line_id_1based;
};

struct VoxelEntry {
    int32_t vx, vy, vz;
    int32_t idx;
};

inline bool voxelLess(const VoxelEntry& a, const VoxelEntry& b) {
    if (a.vx != b.vx) return a.vx < b.vx;
    if (a.vy != b.vy) return a.vy < b.vy;
    if (a.vz != b.vz) return a.vz < b.vz;
    return a.idx < b.idx;
}

inline bool voxelKeyLess(const VoxelEntry& a, const VoxelEntry& b) {
    if (a.vx != b.vx) return a.vx < b.vx;
    if (a.vy != b.vy) return a.vy < b.vy;
    return a.vz < b.vz;
}

inline double distPointToRaySq(const double* pt, const double* orig, const double* dir) {
    const double dx = pt[0] - orig[0];
    const double dy = pt[1] - orig[1];
    const double dz = pt[2] - orig[2];
    const double proj = dx * dir[0] + dy * dir[1] + dz * dir[2];
    const double rx = dx - proj * dir[0];
    const double ry = dy - proj * dir[1];
    const double rz = dz - proj * dir[2];
    return rx * rx + ry * ry + rz * rz;
}

std::vector<int32_t> loadObsCounts(const fs::path& csvPath, int32_t numLines) {
    std::vector<int32_t> counts(static_cast<size_t>(numLines), 0);
    std::ifstream in(csvPath, std::ios::in | std::ios::binary);
    if (!in) return counts;

    std::string line;
    if (!std::getline(in, line)) return counts; // skip header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const char* s = line.c_str();
        char* endp = nullptr;
        long lid = std::strtol(s, &endp, 10);
        if (endp != s && lid >= 1 && lid <= numLines) {
            counts[static_cast<size_t>(lid - 1)] += 1;
        }
    }
    return counts;
}

void writeU32LE(std::ofstream& out, uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
}
void writeU16LE(std::ofstream& out, uint16_t v) {
    out.write(reinterpret_cast<const char*>(&v), 2);
}

// Write uncompressed .npy binary into a ZIP store archive (.npz)
void addNpyToZip(
    const std::string& name,
    const std::string& descr,
    const std::vector<size_t>& shape,
    const void* data,
    size_t nbytes,
    std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries)
{
    std::ostringstream shapeStr;
    shapeStr << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) shapeStr << ", ";
        shapeStr << shape[i];
    }
    if (shape.size() == 1) shapeStr << ",";
    shapeStr << ")";

    std::string dict = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shapeStr.str() + ", }";
    size_t prefixLen = 10 + dict.size() + 1;
    size_t pad = (16 - (prefixLen % 16)) % 16;
    std::string header = dict + std::string(pad, ' ') + "\n";
    uint16_t hlen = static_cast<uint16_t>(header.size());

    std::vector<uint8_t> buf(10 + hlen + nbytes);
    buf[0] = 0x93; buf[1] = 'N'; buf[2] = 'U'; buf[3] = 'M'; buf[4] = 'P'; buf[5] = 'Y';
    buf[6] = 1; buf[7] = 0;
    buf[8] = static_cast<uint8_t>(hlen & 0xFF);
    buf[9] = static_cast<uint8_t>((hlen >> 8) & 0xFF);
    std::memcpy(buf.data() + 10, header.data(), hlen);
    if (nbytes > 0) std::memcpy(buf.data() + 10 + hlen, data, nbytes);
    entries.emplace_back(name, std::move(buf));
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static bool inited = false;
    if (!inited) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        inited = true;
    }
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i)
        c = table[(c ^ data[i]) & 0xFFU] ^ (c >> 8);
    return c ^ 0xFFFFFFFFU;
}

void writeZip(const fs::path& zipPath, const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries) {
    std::ofstream out(zipPath, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open npz for writing: " + zipPath.string());

    struct CentralRec {
        std::string name;
        uint32_t crc;
        uint32_t size;
        uint32_t offset;
    };
    std::vector<CentralRec> central;
    central.reserve(entries.size());

    for (const auto& kv : entries) {
        const std::string& name = kv.first;
        const std::vector<uint8_t>& blob = kv.second;
        uint32_t offset = static_cast<uint32_t>(out.tellp());
        uint32_t crc = crc32_ieee(blob.data(), blob.size());
        uint32_t sz = static_cast<uint32_t>(blob.size());
        uint16_t nlen = static_cast<uint16_t>(name.size());

        writeU32LE(out, 0x04034b50U);
        writeU16LE(out, 20);
        writeU16LE(out, 0);
        writeU16LE(out, 0); // store
        writeU16LE(out, 0);
        writeU16LE(out, 0);
        writeU32LE(out, crc);
        writeU32LE(out, sz);
        writeU32LE(out, sz);
        writeU16LE(out, nlen);
        writeU16LE(out, 0);
        out.write(name.data(), nlen);
        if (sz > 0) out.write(reinterpret_cast<const char*>(blob.data()), sz);
        central.push_back({name, crc, sz, offset});
    }

    uint32_t cdOffset = static_cast<uint32_t>(out.tellp());
    for (const auto& r : central) {
        uint16_t nlen = static_cast<uint16_t>(r.name.size());
        writeU32LE(out, 0x02014b50U);
        writeU16LE(out, 20);
        writeU16LE(out, 20);
        writeU16LE(out, 0);
        writeU16LE(out, 0);
        writeU16LE(out, 0);
        writeU16LE(out, 0);
        writeU32LE(out, r.crc);
        writeU32LE(out, r.size);
        writeU32LE(out, r.size);
        writeU16LE(out, nlen);
        writeU16LE(out, 0);
        writeU16LE(out, 0);
        writeU16LE(out, 0);
        writeU16LE(out, 0);
        writeU32LE(out, 0);
        writeU32LE(out, r.offset);
        out.write(r.name.data(), nlen);
    }
    uint32_t cdSize = static_cast<uint32_t>(out.tellp()) - cdOffset;
    writeU32LE(out, 0x06054b50U);
    writeU16LE(out, 0);
    writeU16LE(out, 0);
    writeU16LE(out, static_cast<uint16_t>(central.size()));
    writeU16LE(out, static_cast<uint16_t>(central.size()));
    writeU32LE(out, cdSize);
    writeU32LE(out, cdOffset);
    writeU16LE(out, 0);
}

struct DSU {
    std::vector<int32_t> parent;
    std::vector<uint8_t> rank;
    explicit DSU(size_t n) : parent(n), rank(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int32_t find(int32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(int32_t a, int32_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank[a] < rank[b]) std::swap(a, b);
        parent[b] = a;
        if (rank[a] == rank[b]) ++rank[a];
    }
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 5 || ((argc - 3) % 2) != 0) {
        std::cerr << "Usage: fuse_blocks <scene_name> <fused_out_dir> <block1_name> <block1_dir> [<block2_name> <block2_dir> ...]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    const std::string scene = argv[1];
    const fs::path outDir(argv[2]);
    fs::create_directories(outDir);

    constexpr double angleDeg = 5.0;
    const double cosMax = std::cos(angleDeg * 3.14159265358979323846 / 180.0);
    constexpr double lenRatioMin = 0.7;
    constexpr double cylRadiusM = 0.25;
    const double cylR2 = cylRadiusM * cylRadiusM;
    constexpr double minOverlap = 0.6;
    constexpr double maxGapRatio = 0.35;

    std::vector<std::string> blockNames;
    std::vector<fs::path> blockDirs;
    for (int a = 3; a < argc; a += 2) {
        blockNames.emplace_back(argv[a]);
        blockDirs.emplace_back(argv[a + 1]);
    }

    std::vector<LineSeg> segs;
    std::vector<std::pair<std::string, size_t>> rawCounts;
    for (size_t b = 0; b < blockNames.size(); ++b) {
        fs::path slPath = blockDirs[b] / "spaceLines.txt";
        fs::path obsPath = blockDirs[b] / "line_observations.csv";
        std::ifstream in(slPath);
        if (!in) throw std::runtime_error("Cannot open " + slPath.string());

        size_t startIdx = segs.size();
        double x1, y1, z1, x2, y2, z2;
        int32_t lid = 0;
        while (in >> x1 >> y1 >> z1 >> x2 >> y2 >> z2) {
            ++lid;
            double dx = x2 - x1, dy = y2 - y1, dz = z2 - z1;
            double len = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(len > 1e-6) || !std::isfinite(len)) continue;
            LineSeg s;
            s.p1[0] = x1; s.p1[1] = y1; s.p1[2] = z1;
            s.p2[0] = x2; s.p2[1] = y2; s.p2[2] = z2;
            s.mid[0] = 0.5 * (x1 + x2);
            s.mid[1] = 0.5 * (y1 + y2);
            s.mid[2] = 0.5 * (z1 + z2);
            s.u[0] = dx / len; s.u[1] = dy / len; s.u[2] = dz / len;
            s.len = len;
            s.obs = 1;
            s.block_idx = static_cast<int32_t>(b);
            s.line_id_1based = lid;
            segs.push_back(s);
        }
        size_t bCount = segs.size() - startIdx;
        rawCounts.emplace_back(blockNames[b], static_cast<size_t>(lid));

        auto obsVec = loadObsCounts(obsPath, lid);
        for (size_t i = startIdx; i < segs.size(); ++i) {
            int32_t lineIdx = segs[i].line_id_1based - 1;
            if (lineIdx >= 0 && lineIdx < static_cast<int32_t>(obsVec.size()) && obsVec[lineIdx] > 0) {
                segs[i].obs = obsVec[lineIdx];
            }
        }
        (void)bCount;
    }

    const int32_t N = static_cast<int32_t>(segs.size());
    std::cout << "[Fuse] Loaded " << N << " lines from " << blockNames.size() << " blocks for " << scene << std::endl;

    // Build voxel index (cell = 1.0 m) sampling along each line at <= 0.8 m step
    constexpr double cell = 1.0;
    constexpr double invCell = 1.0 / cell;
    std::vector<VoxelEntry> entries;
    entries.reserve(static_cast<size_t>(N) * 8);

    for (int32_t i = 0; i < N; ++i) {
        const auto& s = segs[i];
        int ns = std::clamp(static_cast<int>(std::ceil(s.len / 0.8)) + 1, 3, 64);
        int32_t prevVx = std::numeric_limits<int32_t>::min();
        int32_t prevVy = std::numeric_limits<int32_t>::min();
        int32_t prevVz = std::numeric_limits<int32_t>::min();
        for (int k = 0; k < ns; ++k) {
            double t = static_cast<double>(k) / static_cast<double>(ns - 1);
            double x = s.p1[0] + t * (s.p2[0] - s.p1[0]);
            double y = s.p1[1] + t * (s.p2[1] - s.p1[1]);
            double z = s.p1[2] + t * (s.p2[2] - s.p1[2]);
            int32_t vx = static_cast<int32_t>(std::floor(x * invCell));
            int32_t vy = static_cast<int32_t>(std::floor(y * invCell));
            int32_t vz = static_cast<int32_t>(std::floor(z * invCell));
            if (vx != prevVx || vy != prevVy || vz != prevVz) {
                entries.push_back({vx, vy, vz, i});
                prevVx = vx; prevVy = vy; prevVz = vz;
            }
        }
    }
    std::sort(entries.begin(), entries.end(), voxelLess);

    // Parallel candidate pair finding
    int nThreads = 1;
#ifdef _OPENMP
    nThreads = omp_get_max_threads();
#endif
    std::vector<std::vector<std::pair<int32_t, int32_t>>> threadEdges(static_cast<size_t>(nThreads));

#pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& localEdges = threadEdges[static_cast<size_t>(tid)];
        std::vector<int32_t> cands;
        cands.reserve(256);

#pragma omp for schedule(dynamic, 1024)
        for (int32_t i = 0; i < N; ++i) {
            const auto& si = segs[i];
            cands.clear();
            const double qs[3] = {0.25, 0.50, 0.75};
            for (double t : qs) {
                double x = si.p1[0] + t * (si.p2[0] - si.p1[0]);
                double y = si.p1[1] + t * (si.p2[1] - si.p1[1]);
                double z = si.p1[2] + t * (si.p2[2] - si.p1[2]);
                int32_t cx = static_cast<int32_t>(std::floor(x * invCell));
                int32_t cy = static_cast<int32_t>(std::floor(y * invCell));
                int32_t cz = static_cast<int32_t>(std::floor(z * invCell));

                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dz = -1; dz <= 1; ++dz) {
                            VoxelEntry key{cx + dx, cy + dy, cz + dz, 0};
                            auto it = std::lower_bound(entries.begin(), entries.end(), key, voxelKeyLess);
                            while (it != entries.end() && it->vx == key.vx && it->vy == key.vy && it->vz == key.vz) {
                                if (it->idx > i && segs[it->idx].block_idx != si.block_idx) cands.push_back(it->idx);
                                ++it;
                            }
                        }
                    }
                }
            }
            if (cands.empty()) continue;
            std::sort(cands.begin(), cands.end());
            cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

            for (int32_t j : cands) {
                const auto& sj = segs[j];
                if (si.block_idx == sj.block_idx) continue;
                double minL = std::min(si.len, sj.len);
                double maxL = std::max(si.len, sj.len);
                if (minL < lenRatioMin * maxL) continue;

                double dot = si.u[0] * sj.u[0] + si.u[1] * sj.u[1] + si.u[2] * sj.u[2];
                if (std::abs(dot) < cosMax) continue;

                const LineSeg& ref = (si.len >= sj.len) ? si : sj;
                const LineSeg& oth = (si.len >= sj.len) ? sj : si;

                if (distPointToRaySq(oth.p1, ref.p1, ref.u) > cylR2) continue;
                if (distPointToRaySq(oth.p2, ref.p1, ref.u) > cylR2) continue;
                if (distPointToRaySq(ref.mid, oth.p1, oth.u) > cylR2) continue;

                double a1 = 0.0, a2 = ref.len;
                double b1 = (oth.p1[0] - ref.p1[0]) * ref.u[0] + (oth.p1[1] - ref.p1[1]) * ref.u[1] + (oth.p1[2] - ref.p1[2]) * ref.u[2];
                double b2 = (oth.p2[0] - ref.p1[0]) * ref.u[0] + (oth.p2[1] - ref.p1[1]) * ref.u[1] + (oth.p2[2] - ref.p1[2]) * ref.u[2];
                if (b1 > b2) std::swap(b1, b2);

                double ov = std::min(a2, b2) - std::max(a1, b1);
                if (ov < minOverlap * minL) continue;
                double gap = std::max(0.0, std::max(a1, b1) - std::min(a2, b2));
                if (gap > maxGapRatio * minL) continue;

                localEdges.emplace_back(i, j);
            }
        }
    }

    // Release voxel index memory early
    std::vector<VoxelEntry>().swap(entries);

    // Greedy non-transitive anchor clustering (longest-first, cross-block edges only):
    // prevents transitive DSU chaining across dense parallel roof/stair lines.
    std::vector<std::vector<int32_t>> adj(static_cast<size_t>(N));
    size_t edgeCount = 0;
    for (const auto& vec : threadEdges) {
        edgeCount += vec.size();
        for (const auto& e : vec) {
            adj[static_cast<size_t>(e.first)].push_back(e.second);
            adj[static_cast<size_t>(e.second)].push_back(e.first);
        }
    }
    std::vector<std::vector<std::pair<int32_t, int32_t>>>().swap(threadEdges);

    std::vector<int32_t> seedOrder(static_cast<size_t>(N));
    std::iota(seedOrder.begin(), seedOrder.end(), 0);
    std::sort(seedOrder.begin(), seedOrder.end(), [&](int32_t a, int32_t b) {
        if (segs[a].len != segs[b].len) return segs[a].len > segs[b].len;
        if (segs[a].obs != segs[b].obs) return segs[a].obs > segs[b].obs;
        return a < b;
    });

    std::vector<uint8_t> used(static_cast<size_t>(N), 0);
    std::vector<std::pair<int32_t, int32_t>> rootPairs;
    rootPairs.reserve(static_cast<size_t>(N));
    int32_t cid = 0;
    for (int32_t i : seedOrder) {
        if (used[static_cast<size_t>(i)]) continue;
        used[static_cast<size_t>(i)] = 1;
        rootPairs.emplace_back(cid, i);
        for (int32_t j : adj[static_cast<size_t>(i)]) {
            if (!used[static_cast<size_t>(j)]) {
                used[static_cast<size_t>(j)] = 1;
                rootPairs.emplace_back(cid, j);
            }
        }
        ++cid;
    }
    std::vector<std::vector<int32_t>>().swap(adj);
    (void)DSU(0); // keep DSU defined cleanly without unused warning

    struct FusedLine {
        double p1[3], p2[3];
        float len;
        int32_t obsCount;
        int32_t mergedCount;
        size_t memberStart, memberEnd;
    };
    std::vector<FusedLine> fused;
    fused.reserve(static_cast<size_t>(N));
    std::map<int32_t, size_t> sizeHist;

    for (size_t pos = 0; pos < rootPairs.size();) {
        int32_t root = rootPairs[pos].first;
        size_t end = pos + 1;
        while (end < rootPairs.size() && rootPairs[end].first == root) ++end;
        int32_t mcnt = static_cast<int32_t>(end - pos);
        sizeHist[mcnt] += 1;

        if (mcnt == 1) {
            const auto& s = segs[rootPairs[pos].second];
            FusedLine fl;
            for (int k = 0; k < 3; ++k) { fl.p1[k] = s.p1[k]; fl.p2[k] = s.p2[k]; }
            fl.len = static_cast<float>(s.len);
            fl.obsCount = s.obs;
            fl.mergedCount = 1;
            fl.memberStart = pos;
            fl.memberEnd = end;
            fused.push_back(fl);
        } else {
            // Pick anchor (longest line) to orient all members consistently
            int32_t anchorIdx = rootPairs[pos].second;
            for (size_t q = pos + 1; q < end; ++q) {
                int32_t idx = rootPairs[q].second;
                if (segs[idx].len > segs[anchorIdx].len) anchorIdx = idx;
            }
            const double* uRef = segs[anchorIdx].u;

            double wSum = 0.0;
            double uBar[3] = {0.0, 0.0, 0.0};
            double p1Bar[3] = {0.0, 0.0, 0.0};
            double p2Bar[3] = {0.0, 0.0, 0.0};
            int64_t obsTot = 0;

            for (size_t q = pos; q < end; ++q) {
                const auto& s = segs[rootPairs[q].second];
                double w = static_cast<double>(std::max<int32_t>(1, s.obs));
                wSum += w;
                obsTot += s.obs;
                double d = s.u[0] * uRef[0] + s.u[1] * uRef[1] + s.u[2] * uRef[2];
                const double* qa = (d >= 0.0) ? s.p1 : s.p2;
                const double* qb = (d >= 0.0) ? s.p2 : s.p1;
                double sign = (d >= 0.0) ? 1.0 : -1.0;
                for (int k = 0; k < 3; ++k) {
                    uBar[k] += w * sign * s.u[k];
                    p1Bar[k] += w * qa[k];
                    p2Bar[k] += w * qb[k];
                }
            }
            double un = std::sqrt(uBar[0] * uBar[0] + uBar[1] * uBar[1] + uBar[2] * uBar[2]);
            if (un > 1e-12) {
                uBar[0] /= un; uBar[1] /= un; uBar[2] /= un;
            } else {
                uBar[0] = uRef[0]; uBar[1] = uRef[1]; uBar[2] = uRef[2];
            }
            for (int k = 0; k < 3; ++k) {
                p1Bar[k] /= wSum;
                p2Bar[k] /= wSum;
            }
            double cBar[3] = {0.5 * (p1Bar[0] + p2Bar[0]), 0.5 * (p1Bar[1] + p2Bar[1]), 0.5 * (p1Bar[2] + p2Bar[2])};
            double t1 = (p1Bar[0] - cBar[0]) * uBar[0] + (p1Bar[1] - cBar[1]) * uBar[1] + (p1Bar[2] - cBar[2]) * uBar[2];
            double t2 = (p2Bar[0] - cBar[0]) * uBar[0] + (p2Bar[1] - cBar[1]) * uBar[1] + (p2Bar[2] - cBar[2]) * uBar[2];
            FusedLine fl;
            for (int k = 0; k < 3; ++k) {
                fl.p1[k] = cBar[k] + t1 * uBar[k];
                fl.p2[k] = cBar[k] + t2 * uBar[k];
            }
            double fLen = std::abs(t2 - t1);
            fl.len = static_cast<float>(fLen);
            fl.obsCount = static_cast<int32_t>(std::min<int64_t>(obsTot, std::numeric_limits<int32_t>::max()));
            fl.mergedCount = mcnt;
            fl.memberStart = pos;
            fl.memberEnd = end;
            if (fLen > 1e-6) fused.push_back(fl);
        }
        pos = end;
    }

    // Sort descending by length (matching original spaceLines_fused.txt)
    std::vector<size_t> order(fused.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fused[a].len > fused[b].len; });

    const size_t F = fused.size();
    // Write spaceLines_fused.txt & elsrpp_fused.obj
    {
        std::ofstream txt(outDir / "spaceLines_fused.txt", std::ios::trunc);
        std::ofstream obj(outDir / "elsrpp_fused.obj", std::ios::trunc);
        txt << std::fixed << std::setprecision(6);
        obj << std::fixed << std::setprecision(6);
        obj << "# Fused 3D line cloud for " << scene << " (" << F << " lines)\n";
        size_t vIdx = 1;
        for (size_t idx : order) {
            const auto& fl = fused[idx];
            txt << fl.p1[0] << " " << fl.p1[1] << " " << fl.p1[2] << " "
                << fl.p2[0] << " " << fl.p2[1] << " " << fl.p2[2] << "\n";
            obj << "v " << fl.p1[0] << " " << fl.p1[1] << " " << fl.p1[2] << "\n";
            obj << "v " << fl.p2[0] << " " << fl.p2[1] << " " << fl.p2[2] << "\n";
            obj << "l " << vIdx << " " << (vIdx + 1) << "\n";
            vIdx += 2;
        }
    }

    // Write line_fusion_meta.npz & line_fusion_members.npz
    std::vector<int32_t> metaObs(F), metaMerged(F);
    std::vector<float> metaLen(F);
    std::vector<int64_t> clusterOffsets(F + 1);
    clusterOffsets[0] = 0;
    std::vector<int16_t> memBlockIdx;
    std::vector<int32_t> memLineId;
    memBlockIdx.reserve(static_cast<size_t>(N));
    memLineId.reserve(static_cast<size_t>(N));

    double lenSum = 0.0;
    for (size_t outI = 0; outI < F; ++outI) {
        const auto& fl = fused[order[outI]];
        metaObs[outI] = fl.obsCount;
        metaMerged[outI] = fl.mergedCount;
        metaLen[outI] = fl.len;
        lenSum += static_cast<double>(fl.len);
        for (size_t q = fl.memberStart; q < fl.memberEnd; ++q) {
            const auto& s = segs[rootPairs[q].second];
            memBlockIdx.push_back(static_cast<int16_t>(s.block_idx));
            memLineId.push_back(s.line_id_1based);
        }
        clusterOffsets[outI + 1] = static_cast<int64_t>(memLineId.size());
    }

    {
        std::vector<std::pair<std::string, std::vector<uint8_t>>> zipEntries;
        addNpyToZip("obs_count.npy", "<i4", {F}, metaObs.data(), F * sizeof(int32_t), zipEntries);
        addNpyToZip("merged_count.npy", "<i4", {F}, metaMerged.data(), F * sizeof(int32_t), zipEntries);
        addNpyToZip("length.npy", "<f4", {F}, metaLen.data(), F * sizeof(float), zipEntries);
        writeZip(outDir / "line_fusion_meta.npz", zipEntries);
    }
    {
        size_t maxBName = 1;
        for (const auto& bn : blockNames) maxBName = std::max(maxBName, bn.size());
        std::vector<char> bNameBuf(blockNames.size() * maxBName, '\0');
        for (size_t b = 0; b < blockNames.size(); ++b) {
            std::memcpy(bNameBuf.data() + b * maxBName, blockNames[b].data(), blockNames[b].size());
        }
        std::vector<std::pair<std::string, std::vector<uint8_t>>> zipEntries;
        addNpyToZip("block_names.npy", "|S" + std::to_string(maxBName), {blockNames.size()},
                    bNameBuf.data(), bNameBuf.size(), zipEntries);
        addNpyToZip("cluster_offsets.npy", "<i8", {F + 1}, clusterOffsets.data(),
                    (F + 1) * sizeof(int64_t), zipEntries);
        addNpyToZip("member_block_idx.npy", "<i2", {memBlockIdx.size()}, memBlockIdx.data(),
                    memBlockIdx.size() * sizeof(int16_t), zipEntries);
        addNpyToZip("member_line_id.npy", "<i4", {memLineId.size()}, memLineId.data(),
                    memLineId.size() * sizeof(int32_t), zipEntries);
        writeZip(outDir / "line_fusion_members.npz", zipEntries);
    }

    double p10 = 0.0, p50 = 0.0, p90 = 0.0, lmax = 0.0, lmean = 0.0;
    if (F > 0) {
        // metaLen is sorted descending!
        lmax = metaLen.front();
        p90 = metaLen[static_cast<size_t>(0.10 * static_cast<double>(F - 1))];
        p50 = metaLen[static_cast<size_t>(0.50 * static_cast<double>(F - 1))];
        p10 = metaLen[static_cast<size_t>(0.90 * static_cast<double>(F - 1))];
        lmean = lenSum / static_cast<double>(F);
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    size_t removed = (static_cast<size_t>(N) >= F) ? (static_cast<size_t>(N) - F) : 0;
    double redPct = (N > 0) ? (100.0 * static_cast<double>(removed) / static_cast<double>(N)) : 0.0;

    {
        std::ofstream jf(outDir / "fusion_summary.json", std::ios::trunc);
        jf << std::fixed << std::setprecision(4);
        jf << "{\n";
        jf << "  \"scene\": \"" << scene << "\",\n";
        jf << "  \"params\": {\n"
           << "    \"angle_deg\": " << angleDeg << ",\n"
           << "    \"len_ratio\": " << lenRatioMin << ",\n"
           << "    \"cyl_radius_m\": " << cylRadiusM << ",\n"
           << "    \"min_overlap\": " << minOverlap << ",\n"
           << "    \"max_gap_ratio\": " << maxGapRatio << ",\n"
           << "    \"cross_block_only\": true\n"
           << "  },\n";
        jf << "  \"raw_block_lines\": {\n";
        for (size_t i = 0; i < rawCounts.size(); ++i) {
            jf << "    \"" << rawCounts[i].first << "\": " << rawCounts[i].second
               << (i + 1 < rawCounts.size() ? "," : "") << "\n";
        }
        jf << "  },\n";
        jf << "  \"raw_total_lines\": " << N << ",\n";
        jf << "  \"fused_total_lines\": " << F << ",\n";
        jf << "  \"merged_duplicates_removed\": " << removed << ",\n";
        jf << "  \"reduction_pct\": " << std::setprecision(2) << redPct << ",\n";
        jf << "  \"cluster_size_hist\": {\n";
        size_t hi = 0;
        for (const auto& kv : sizeHist) {
            jf << "    \"" << kv.first << "\": " << kv.second
               << (++hi < sizeHist.size() ? "," : "") << "\n";
        }
        jf << "  },\n";
        jf << std::setprecision(4);
        jf << "  \"fused_length_m\": {\n"
           << "    \"p10\": " << p10 << ",\n"
           << "    \"p50\": " << p50 << ",\n"
           << "    \"p90\": " << p90 << ",\n"
           << "    \"max\": " << lmax << ",\n"
           << "    \"mean\": " << lmean << ",\n"
           << std::setprecision(2) << "    \"sum\": " << lenSum << "\n"
           << "  },\n";
        jf << "  \"candidate_edges\": " << edgeCount << ",\n";
        jf << "  \"seconds\": " << secs << "\n";
        jf << "}\n";
    }

    std::cout << "[Fuse] " << scene << ": raw=" << N << " -> fused=" << F
              << " (removed=" << removed << ", " << std::fixed << std::setprecision(2)
              << redPct << "%) in " << secs << "s" << std::endl;
    return 0;
}