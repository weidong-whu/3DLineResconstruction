#include "LineExport.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

static void check(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

static std::vector<std::string> readLines(const fs::path& file)
{
    std::ifstream input(file);
    check(bool(input), "Output file is missing");
    std::vector<std::string> result;
    for (std::string line; std::getline(input, line);) result.push_back(line);
    return result;
}

static std::vector<std::string> csvRow(const std::string& row)
{
    std::vector<std::string> fields;
    std::string cell;
    bool quoted = false;
    for (std::size_t i = 0; i < row.size(); ++i)
    {
        if (row[i] == '"')
        {
            if (quoted && i + 1 < row.size() && row[i + 1] == '"') { cell += '"'; ++i; }
            else quoted = !quoted;
        }
        else if (row[i] == ',' && !quoted) { fields.push_back(cell); cell.clear(); }
        else cell += row[i];
    }
    check(!quoted, "Unterminated CSV quote");
    fields.push_back(cell);
    return fields;
}

int main(int argc, char** argv)
{
    try
    {
        const fs::path output = argc > 1 ? argv[1] : "build/tests/line_export_check";
        const std::vector<std::string> names = {"image,zero.jpg", "image \"one\".jpg", "image_two.jpg"};
        std::vector<cv::Mat> detected(3);
        for (int camera = 0; camera < 3; ++camera)
        {
            detected[camera].create(2, 4, CV_32FC1);
            for (int row = 0; row < 2; ++row)
                for (int coordinate = 0; coordinate < 4; ++coordinate)
                    detected[camera].at<float>(row, coordinate) = float(100 * camera + 10 * row + coordinate);
        }
        SPACE_REC tracks;
        tracks.counters = (cv::Mat_<float>(3, 1) << 4, 3, 3);
        tracks.camid = (cv::Mat_<float>(3, 4) << 2, 0, 1, 99, 0, 1, 2, 0, 1, 2, 0, 0);
        tracks.lineid = (cv::Mat_<float>(3, 4) << 1, 1, 0, 99, 0, 1, 0, 0, 1, 0, 1, 0);
        tracks.clusters = (cv::Mat_<float>(3, 4) << 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0);
        // Different track/output order catches accidental use of the output row as track ID.
        // Track 0 must remain present; rejected observations include deliberately invalid IDs.
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const cv::Mat lines = (cv::Mat_<float>(5, 7) <<
            2, 101, 102, 103, 104, 105, 106,
            0, 1, 2, 3, 4, 5, 6,
            1, 10, 10, 10, 12, 12, 12,
            2, nan, 2, 3, 4, 5, 6,
            2, 7, 7, 7, 7, 7, 7);
        const auto stats = exportLineResults((output / "selected").string(), lines, tracks, detected, names);
        check(stats.lines == 2 && stats.observations == 4, "Wrong exported line/observation count");
        check(stats.excludedObservations == 3 && stats.insufficientSupport == 1 && stats.invalidGeometry == 2,
              "Invalid geometry or observation membership was not filtered correctly");

        const auto obj = readLines(output / "selected/elsrpp.obj");
        const auto geometry = readLines(output / "selected/spaceLines.txt");
        const auto cams = readLines(output / "selected/cams.txt");
        const auto labels = readLines(output / "selected/camName.txt");
        const auto csv = readLines(output / "selected/line_observations.csv");
        check(obj.size() == 6 && geometry.size() == 2 && cams.size() == 2 && labels == names && csv.size() == 5,
              "Geometry and provenance files have inconsistent row counts");
        check(obj[4] == "l 1 2" && obj[5] == "l 3 4", "OBJ indices do not match output line IDs");
        check(cams[0] == "1 0" && cams[1] == "2 0", "cams.txt includes rejected candidates or wrong tracks");
        check(geometry[0] == "101 102 103 104 105 106" && geometry[1] == "1 2 3 4 5 6",
              "Track zero was dropped or line order changed");
        for (int row = 0; row < 2; ++row)
        {
            std::istringstream points(geometry[row]);
            for (int vertex = 0; vertex < 2; ++vertex)
            {
                std::istringstream entry(obj[row * 2 + vertex]);
                std::string tag; entry >> tag;
                check(tag == "v", "Expected OBJ vertex");
                for (int axis = 0; axis < 3; ++axis)
                {
                    float textValue, objValue; points >> textValue; entry >> objValue;
                    check(textValue == objValue, "OBJ geometry differs from spaceLines.txt");
                }
            }
        }
        const int expectedCameras[] = {1, 0, 2, 0};
        const int expectedLines[] = {1, 1, 1, 1};
        const std::string expectedRoles[] = {"initial_pair", "support", "initial_pair", "initial_pair"};
        for (int row = 0; row < 4; ++row)
        {
            const auto fields = csvRow(csv[row + 1]);
            check(fields.size() == 10 && std::stoi(fields[0]) == row / 2 + 1, "Wrong CSV output line ID");
            check(std::stoi(fields[1]) == (row < 2 ? 2 : 0), "Wrong internal track ID");
            check(std::stoi(fields[2]) == expectedCameras[row] && fields[3] == names[expectedCameras[row]],
                  "Camera ID/name mapping or CSV quoting is wrong");
            check(std::stoi(fields[4]) == expectedLines[row] && fields[9] == expectedRoles[row],
                  "Wrong image-line ID or source role");
            for (int axis = 0; axis < 4; ++axis)
                check(std::stof(fields[5 + axis]) == detected[expectedCameras[row]].at<float>(expectedLines[row], axis),
                      "CSV endpoints do not identify the selected image line");
        }

        const auto empty = exportLineResults((output / "empty").string(), cv::Mat(), SPACE_REC(), detected, names);
        check(empty.lines == 0 && readLines(output / "empty/elsrpp.obj").empty() &&
              readLines(output / "empty/cams.txt").empty() &&
              readLines(output / "empty/spaceLines.txt").empty() &&
              readLines(output / "empty/line_observations.csv").size() == 1,
              "Empty reconstruction does not have consistent outputs");

        SPACE_REC badTracks = tracks;
        badTracks.camid = tracks.camid.clone();
        badTracks.camid.at<float>(2, 0) = 99;
        bool rejected = false;
        try { exportLineResults((output / "invalid").string(), lines, badTracks, detected, names); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected && !fs::exists(output / "invalid"), "Invalid selected camera metadata was silently exported");

        cv::Mat badLines = lines.clone();
        badLines.at<float>(0, 0) = -1;
        rejected = false;
        try { exportLineResults((output / "invalid_track").string(), badLines, tracks, detected, names); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "Invalid track ID was silently accepted");

        std::ofstream(output / "blocked") << "file, not directory";
        rejected = false;
        try { exportLineResults((output / "blocked").string(), lines, tracks, detected, names); }
        catch (const std::exception&) { rejected = true; }
        check(rejected, "Output failure was not reported");
        std::cout << "PASS: track zero, unified geometry/indexing, selected views, 2D endpoints, CSV names, empty/invalid outputs\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
