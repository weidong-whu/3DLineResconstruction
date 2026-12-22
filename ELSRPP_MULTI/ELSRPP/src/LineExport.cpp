#include "LineExport.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>

namespace
{
struct Observation
{
    int camera;
    int line;
    int slot;
};

struct ExportRow
{
    int row;
    int track;
};

int checkedIndex(float value, int limit, const char* label)
{
    if (!std::isfinite(value) || value < 0 || value >= limit || value != std::trunc(value))
        throw std::runtime_error(std::string("Invalid ") + label + " in line export");
    return static_cast<int>(value);
}

void checkTracks(const SPACE_REC& tracks)
{
    if (tracks.counters.type() != CV_32FC1 || tracks.counters.cols != 1 ||
        tracks.camid.type() != CV_32FC1 || tracks.lineid.type() != CV_32FC1 ||
        tracks.clusters.type() != CV_32FC1 ||
        tracks.camid.rows != tracks.counters.rows ||
        tracks.lineid.size() != tracks.camid.size() ||
        tracks.clusters.size() != tracks.camid.size())
        throw std::invalid_argument("Inconsistent observation matrices in line export");
}

// Use exactly the same membership mask as validateInImage/reconstructLine.
// Rejected candidates are never interpreted as contributing observations.
std::size_t collectObservations(int track, const SPACE_REC& tracks,
                                const std::vector<cv::Mat>& imageLines,
                                std::vector<Observation>& observations)
{
    observations.clear();
    const float countValue = tracks.counters.at<float>(track, 0);
    if (!std::isfinite(countValue) || countValue < 0 ||
        countValue > tracks.camid.cols || countValue != std::trunc(countValue))
        throw std::runtime_error("Invalid observation count in line export");
    const int count = static_cast<int>(countValue);
    std::size_t excluded = 0;
    for (int slot = 0; slot < count; ++slot)
    {
        const float membership = tracks.clusters.at<float>(track, slot);
        if (!std::isfinite(membership))
            throw std::runtime_error("Invalid observation membership in line export");
        if (membership == 0)
        {
            ++excluded;
            continue;
        }
        const int camera = checkedIndex(tracks.camid.at<float>(track, slot),
                                        static_cast<int>(imageLines.size()), "camera ID");
        const cv::Mat& detected = imageLines[camera];
        if (detected.type() != CV_32FC1 || detected.cols < 4)
            throw std::runtime_error("Invalid image-line matrix in line export");
        const int line = checkedIndex(tracks.lineid.at<float>(track, slot), detected.rows,
                                      "image-line ID");
        for (int coordinate = 0; coordinate < 4; ++coordinate)
            if (!std::isfinite(detected.at<float>(line, coordinate)))
                throw std::runtime_error("Nonfinite image-line endpoint in line export");
        observations.push_back({camera, line, slot});
    }
    return excluded;
}

bool validGeometry(const float* coordinates)
{
    for (int i = 0; i < 6; ++i)
        if (!std::isfinite(coordinates[i])) return false;
    double lengthSquared = 0;
    for (int i = 0; i < 3; ++i)
    {
        const double delta = double(coordinates[i]) - coordinates[i + 3];
        lengthSquared += delta * delta;
    }
    return lengthSquared > 0;
}

void writeCsvName(std::ostream& output, const std::string& name)
{
    output << '"';
    for (char c : name)
    {
        if (c == '"') output << '"';
        output << c;
    }
    output << '"';
}

std::ofstream openOutput(const std::filesystem::path& path)
{
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot create line output: " + path.string());
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<float>::max_digits10);
    return output;
}
} // namespace

LineExportStats exportLineResults(const std::string& outputFolder,
                                 const cv::Mat& lines3D,
                                 const SPACE_REC& tracks,
                                 const std::vector<cv::Mat>& imageLines,
                                 const std::vector<std::string>& imageNames,
                                 const cv::Vec3d& worldOrigin)
{
    if (imageLines.size() != imageNames.size())
        throw std::invalid_argument("Image names and image-line matrices do not match");
    for (const std::string& name : imageNames)
        if (name.empty() || name.find_first_of("\r\n") != std::string::npos)
            throw std::invalid_argument("Image labels must occupy one line in camName.txt");
    if (!lines3D.empty())
    {
        if (lines3D.type() != CV_32FC1 || lines3D.cols < 7)
            throw std::invalid_argument("Expected track ID and six 3D coordinates in line export");
        checkTracks(tracks);
    }

    LineExportStats stats;
    std::vector<ExportRow> rows;
    std::vector<Observation> observations;
    rows.reserve(lines3D.rows);
    // Validate all selected metadata before opening/truncating any output file.
    // Keep only row indices in memory; observation records are streamed below.
    for (int row = 0; row < lines3D.rows; ++row)
    {
        const int track = checkedIndex(lines3D.at<float>(row, 0), tracks.counters.rows, "track ID");
        if (!validGeometry(lines3D.ptr<float>(row) + 1))
        {
            ++stats.invalidGeometry;
            continue;
        }
        const std::size_t excluded = collectObservations(track, tracks, imageLines, observations);
        const bool twoCameras = !observations.empty() &&
            std::any_of(observations.begin(), observations.end(), [&](const Observation& obs) {
                return obs.camera != observations.front().camera;
            });
        if (!twoCameras)
        {
            ++stats.insufficientSupport;
            continue;
        }
        rows.push_back({row, track});
        stats.observations += observations.size();
        stats.excludedObservations += excluded;
    }
    stats.lines = rows.size();

    const std::filesystem::path folder(outputFolder);
    std::filesystem::create_directories(folder);
    auto obj = openOutput(folder / "elsrpp.obj");
    auto coordinates = openOutput(folder / "spaceLines.txt");
    auto cameras = openOutput(folder / "cams.txt");
    auto names = openOutput(folder / "camName.txt");
    auto sources = openOutput(folder / "line_observations.csv");
    for (const std::string& name : imageNames) names << name << '\n';
    sources << "line_id,track_id,camera_id,image_name,image_line_id,x1,y1,x2,y2,source_role\n";

    const bool hasOrigin = (worldOrigin[0] != 0.0 || worldOrigin[1] != 0.0 || worldOrigin[2] != 0.0);
    if (hasOrigin)
    {
        obj << std::setprecision(std::numeric_limits<double>::max_digits10);
        coordinates << std::setprecision(std::numeric_limits<double>::max_digits10);
    }

    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        const ExportRow& selected = rows[i];
        const float* point = lines3D.ptr<float>(selected.row) + 1;
        const double coords[6] = {
            static_cast<double>(point[0]) + worldOrigin[0],
            static_cast<double>(point[1]) + worldOrigin[1],
            static_cast<double>(point[2]) + worldOrigin[2],
            static_cast<double>(point[3]) + worldOrigin[0],
            static_cast<double>(point[4]) + worldOrigin[1],
            static_cast<double>(point[5]) + worldOrigin[2]
        };
        obj << "v " << coords[0] << ' ' << coords[1] << ' ' << coords[2] << '\n'
            << "v " << coords[3] << ' ' << coords[4] << ' ' << coords[5] << '\n';
        for (int j = 0; j < 6; ++j) coordinates << (j == 0 ? "" : " ") << coords[j];
        coordinates << '\n';

        collectObservations(selected.track, tracks, imageLines, observations);
        for (std::size_t j = 0; j < observations.size(); ++j)
        {
            const Observation& obs = observations[j];
            cameras << (j == 0 ? "" : " ") << obs.camera;
            sources << i + 1 << ',' << selected.track << ',' << obs.camera << ',';
            writeCsvName(sources, imageNames[obs.camera]);
            sources << ',' << obs.line;
            const float* imageLine = imageLines[obs.camera].ptr<float>(obs.line);
            for (int coordinate = 0; coordinate < 4; ++coordinate)
                sources << ',' << imageLine[coordinate];
            sources << ',' << (obs.slot < 2 ? "initial_pair" : "support") << '\n';
        }
        cameras << '\n';
    }
    for (std::size_t i = 0; i < rows.size(); ++i)
        obj << "l " << i * 2 + 1 << ' ' << i * 2 + 2 << '\n';
    obj.close();
    coordinates.close();
    cameras.close();
    names.close();
    sources.close();
    return stats;
}
