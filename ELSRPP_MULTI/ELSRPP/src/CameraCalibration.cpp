#include "CameraCalibration.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace
{
std::string toLowerCopy(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string normalizePathKey(std::string s)
{
    std::replace(s.begin(), s.end(), '\\', '/');
    return toLowerCopy(std::move(s));
}

bool extractTagValue(const std::string& line, const std::string& tag, std::string& value)
{
    const std::string open = "<" + tag + ">";
    const std::string close = "</" + tag + ">";
    const size_t p0 = line.find(open);
    if (p0 == std::string::npos)
        return false;
    const size_t v0 = p0 + open.size();
    const size_t p1 = line.find(close, v0);
    if (p1 == std::string::npos)
        return false;
    value = line.substr(v0, p1 - v0);
    return true;
}

bool extractTagDouble(const std::string& line, const std::string& tag, double& out)
{
    std::string raw;
    if (!extractTagValue(line, tag, raw))
        return false;
    try
    {
        size_t idx = 0;
        const double val = std::stod(raw, &idx);
        if (idx == 0 || !std::isfinite(val))
            return false;
        out = val;
        return true;
    }
    catch (const std::exception&)
    {
        return false;
    }
}

bool extractTagInt(const std::string& line, const std::string& tag, int& out)
{
    std::string raw;
    if (!extractTagValue(line, tag, raw))
        return false;
    try
    {
        size_t idx = 0;
        const int val = std::stoi(raw, &idx);
        if (idx == 0)
            return false;
        out = val;
        return true;
    }
    catch (const std::exception&)
    {
        return false;
    }
}

void registerImageMapping(CalibrationSet& set, const std::string& imagePath, int sensorIdx)
{
    if (imagePath.empty())
        return;
    const std::string norm = normalizePathKey(imagePath);
    set.pathToSensor.emplace(norm, sensorIdx);

    const std::filesystem::path p(norm);
    const std::string fname = toLowerCopy(p.filename().string());
    const std::string stem = toLowerCopy(p.stem().string());
    if (!fname.empty())
        set.nameToSensor.emplace(fname, sensorIdx);
    if (!stem.empty())
        set.stemToSensor.emplace(stem, sensorIdx);
}

CalibrationSet loadBlocksExchangeXml(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Cannot open XML calibration file: " + path);

    CalibrationSet result;
    bool inPhotogroup = false;
    bool inPrincipalPoint = false;
    bool inDistortion = false;
    bool inImageDims = false;
    bool inPhoto = false;

    CameraCalibration cur;
    double px = 0.0, py = 0.0;
    bool hasPx = false, hasPy = false;
    double aspect = 1.0, skew = 0.0;
    int curSensorIdx = -1;

    auto ensureSensorPushed = [&]() {
        if (curSensorIdx >= 0)
            return;
        if (cur.width > 0 && cur.height > 0 && std::isfinite(cur.f) && cur.f > 0.0)
        {
            if (hasPx)
                cur.cx = px - (0.5 * static_cast<double>(cur.width) - 0.5);
            if (hasPy)
                cur.cy = py - (0.5 * static_cast<double>(cur.height) - 0.5);
            cur.b1 = cur.f * (aspect - 1.0);
            cur.b2 = skew;
            curSensorIdx = static_cast<int>(result.sensors.size());
            result.sensors.push_back(cur);
        }
    };

    std::string line;
    while (std::getline(in, line))
    {
        if (line.find("</Photogroups>") != std::string::npos)
            break;

        if (line.find("<Photogroup>") != std::string::npos)
        {
            inPhotogroup = true;
            inPrincipalPoint = false;
            inDistortion = false;
            inImageDims = false;
            inPhoto = false;
            cur = CameraCalibration{};
            px = 0.0;
            py = 0.0;
            hasPx = false;
            hasPy = false;
            aspect = 1.0;
            skew = 0.0;
            curSensorIdx = -1;
            continue;
        }
        if (!inPhotogroup)
            continue;

        if (line.find("</Photogroup>") != std::string::npos)
        {
            ensureSensorPushed();
            inPhotogroup = false;
            continue;
        }

        if (line.find("<ImageDimensions>") != std::string::npos) { inImageDims = true; continue; }
        if (line.find("</ImageDimensions>") != std::string::npos) { inImageDims = false; continue; }
        if (line.find("<PrincipalPoint>") != std::string::npos) { inPrincipalPoint = true; continue; }
        if (line.find("</PrincipalPoint>") != std::string::npos) { inPrincipalPoint = false; continue; }
        if (line.find("<Distortion>") != std::string::npos) { inDistortion = true; continue; }
        if (line.find("</Distortion>") != std::string::npos) { inDistortion = false; continue; }

        if (line.find("<Photo>") != std::string::npos)
        {
            ensureSensorPushed();
            inPhoto = true;
            continue;
        }
        if (line.find("</Photo>") != std::string::npos)
        {
            inPhoto = false;
            continue;
        }

        if (inPhoto)
        {
            std::string imgPath;
            if (curSensorIdx >= 0 && extractTagValue(line, "ImagePath", imgPath))
                registerImageMapping(result, imgPath, curSensorIdx);
            continue;
        }

        if (inImageDims)
        {
            extractTagInt(line, "Width", cur.width);
            extractTagInt(line, "Height", cur.height);
        }
        else if (inPrincipalPoint)
        {
            if (extractTagDouble(line, "x", px)) hasPx = true;
            if (extractTagDouble(line, "y", py)) hasPy = true;
        }
        else if (inDistortion)
        {
            extractTagDouble(line, "K1", cur.k1);
            extractTagDouble(line, "K2", cur.k2);
            extractTagDouble(line, "K3", cur.k3);
            extractTagDouble(line, "K4", cur.k4);
            extractTagDouble(line, "P1", cur.p1);
            extractTagDouble(line, "P2", cur.p2);
        }
        else
        {
            extractTagDouble(line, "FocalLengthPixels", cur.f);
            extractTagDouble(line, "AspectRatio", aspect);
            extractTagDouble(line, "Skew", skew);
        }
    }

    if (result.sensors.empty())
        throw std::runtime_error("No valid Photogroup calibration found in XML: " + path);
    return result;
}

// Lightweight JSON parser sufficient for city_1.calibration.json schema.
struct JsonParser
{
    const std::string& s;
    size_t pos = 0;

    void skipWs()
    {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos])))
            ++pos;
    }

    char peek()
    {
        skipWs();
        if (pos >= s.size())
            throw std::runtime_error("Unexpected end of JSON");
        return s[pos];
    }

    void expect(char c)
    {
        if (peek() != c)
            throw std::runtime_error(std::string("Expected '") + c + "' in JSON");
        ++pos;
    }

    std::string parseString()
    {
        expect('"');
        std::string out;
        while (pos < s.size())
        {
            const char c = s[pos++];
            if (c == '"')
                return out;
            if (c == '\\')
            {
                if (pos >= s.size())
                    throw std::runtime_error("Unterminated JSON escape");
                const char e = s[pos++];
                switch (e)
                {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            }
            else
            {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    double parseNumber()
    {
        skipWs();
        size_t idx = 0;
        const double val = std::stod(s.substr(pos), &idx);
        if (idx == 0)
            throw std::runtime_error("Invalid JSON number");
        pos += idx;
        return val;
    }

    void skipValue()
    {
        const char c = peek();
        if (c == '"')
        {
            parseString();
        }
        else if (c == '{')
        {
            ++pos;
            if (peek() == '}') { ++pos; return; }
            while (true)
            {
                parseString();
                expect(':');
                skipValue();
                if (peek() == ',') { ++pos; continue; }
                expect('}');
                break;
            }
        }
        else if (c == '[')
        {
            ++pos;
            if (peek() == ']') { ++pos; return; }
            while (true)
            {
                skipValue();
                if (peek() == ',') { ++pos; continue; }
                expect(']');
                break;
            }
        }
        else if (c == 't')
        {
            if (s.compare(pos, 4, "true") != 0) throw std::runtime_error("Invalid JSON literal");
            pos += 4;
        }
        else if (c == 'f')
        {
            if (s.compare(pos, 5, "false") != 0) throw std::runtime_error("Invalid JSON literal");
            pos += 5;
        }
        else if (c == 'n')
        {
            if (s.compare(pos, 4, "null") != 0) throw std::runtime_error("Invalid JSON literal");
            pos += 4;
        }
        else
        {
            parseNumber();
        }
    }
};

CalibrationSet loadJsonCalibration(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Cannot open JSON calibration file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    JsonParser p{text};
    CalibrationSet result;
    p.expect('{');
    if (p.peek() != '}')
    {
        while (true)
        {
            const std::string key = p.parseString();
            p.expect(':');
            if (key == "sensors")
            {
                p.expect('[');
                if (p.peek() != ']')
                {
                    while (true)
                    {
                        CameraCalibration cal;
                        p.expect('{');
                        if (p.peek() != '}')
                        {
                            while (true)
                            {
                                const std::string sk = p.parseString();
                                p.expect(':');
                                if (sk == "f") cal.f = p.parseNumber();
                                else if (sk == "cx") cal.cx = p.parseNumber();
                                else if (sk == "cy") cal.cy = p.parseNumber();
                                else if (sk == "b1") cal.b1 = p.parseNumber();
                                else if (sk == "b2") cal.b2 = p.parseNumber();
                                else if (sk == "k1") cal.k1 = p.parseNumber();
                                else if (sk == "k2") cal.k2 = p.parseNumber();
                                else if (sk == "k3") cal.k3 = p.parseNumber();
                                else if (sk == "k4") cal.k4 = p.parseNumber();
                                else if (sk == "p1") cal.p1 = p.parseNumber();
                                else if (sk == "p2") cal.p2 = p.parseNumber();
                                else if (sk == "width") cal.width = static_cast<int>(std::llround(p.parseNumber()));
                                else if (sk == "height") cal.height = static_cast<int>(std::llround(p.parseNumber()));
                                else p.skipValue();
                                if (p.peek() == ',') { ++p.pos; continue; }
                                p.expect('}');
                                break;
                            }
                        }
                        else { ++p.pos; }
                        result.sensors.push_back(cal);
                        if (p.peek() == ',') { ++p.pos; continue; }
                        p.expect(']');
                        break;
                    }
                }
                else { ++p.pos; }
            }
            else if (key == "images")
            {
                p.expect('[');
                if (p.peek() != ']')
                {
                    while (true)
                    {
                        std::string name;
                        int sensor = -1;
                        p.expect('{');
                        if (p.peek() != '}')
                        {
                            while (true)
                            {
                                const std::string ik = p.parseString();
                                p.expect(':');
                                if (ik == "name") name = p.parseString();
                                else if (ik == "sensor") sensor = static_cast<int>(std::llround(p.parseNumber()));
                                else p.skipValue();
                                if (p.peek() == ',') { ++p.pos; continue; }
                                p.expect('}');
                                break;
                            }
                        }
                        else { ++p.pos; }
                        if (!name.empty() && sensor >= 0)
                            registerImageMapping(result, name, sensor);
                        if (p.peek() == ',') { ++p.pos; continue; }
                        p.expect(']');
                        break;
                    }
                }
                else { ++p.pos; }
            }
            else
            {
                p.skipValue();
            }
            if (p.peek() == ',') { ++p.pos; continue; }
            p.expect('}');
            break;
        }
    }

    if (result.sensors.empty())
        throw std::runtime_error("No sensors found in JSON calibration: " + path);
    return result;
}

struct RectSegment
{
    float x1, y1, x2, y2;
};

void emitUndistortedSegment(const CameraCalibration& calib,
                            double x1_cv, double y1_cv, double x2_cv, double y2_cv,
                            int depth, std::vector<RectSegment>& out)
{
    double u1 = 0.0, v1 = 0.0, u2 = 0.0, v2 = 0.0;
    if (!calib.undistortMetashapePixel(x1_cv + 0.5, y1_cv + 0.5, u1, v1) ||
        !calib.undistortMetashapePixel(x2_cv + 0.5, y2_cv + 0.5, u2, v2))
        return;

    const double dx = u2 - u1;
    const double dy = v2 - v1;
    const double chord = std::hypot(dx, dy);
    if (!std::isfinite(chord) || chord < 1.0)
        return;

    if (depth < 3 && chord > 20.0)
    {
        const double xm_cv = 0.5 * (x1_cv + x2_cv);
        const double ym_cv = 0.5 * (y1_cv + y2_cv);
        double um = 0.0, vm = 0.0;
        if (calib.undistortMetashapePixel(xm_cv + 0.5, ym_cv + 0.5, um, vm))
        {
            const double dev = std::abs(dy * (um - u1) - dx * (vm - v1)) / chord;
            if (dev > 1.0)
            {
                emitUndistortedSegment(calib, x1_cv, y1_cv, xm_cv, ym_cv, depth + 1, out);
                emitUndistortedSegment(calib, xm_cv, ym_cv, x2_cv, y2_cv, depth + 1, out);
                return;
            }
        }
    }

    out.push_back({static_cast<float>(u1), static_cast<float>(v1),
                   static_cast<float>(u2), static_cast<float>(v2)});
}
} // namespace

bool CameraCalibration::valid() const
{
    return width > 0 && height > 0 && std::isfinite(f) && f > 0.0 && std::isfinite(f + b1) &&
           std::abs(f + b1) > 1e-6 && std::isfinite(cx) && std::isfinite(cy) && std::isfinite(b2) &&
           std::isfinite(k1) && std::isfinite(k2) && std::isfinite(k3) && std::isfinite(k4) &&
           std::isfinite(p1) && std::isfinite(p2);
}

void CameraCalibration::distortNormalizedToMetashapePixel(double x, double y, double& u_ms, double& v_ms) const
{
    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2 + k4 * r4 * r4;
    const double xd = x * rad + p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y;
    const double yd = y * rad + p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y;
    u_ms = 0.5 * static_cast<double>(width) + cx + (f + b1) * xd + b2 * yd;
    v_ms = 0.5 * static_cast<double>(height) + cy + f * yd;
}

bool CameraCalibration::undistortMetashapePixel(double u_ms, double v_ms, double& u_rect, double& v_rect) const
{
    if (!valid() || !std::isfinite(u_ms) || !std::isfinite(v_ms))
        return false;

    const double yd = (v_ms - 0.5 * static_cast<double>(height) - cy) / f;
    const double xd = (u_ms - 0.5 * static_cast<double>(width) - cx - b2 * yd) / (f + b1);
    if (!std::isfinite(xd) || !std::isfinite(yd))
        return false;

    double x = xd;
    double y = yd;
    for (int iter = 0; iter < 25; ++iter)
    {
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2 + k4 * r4 * r4;
        const double drad = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4 + 4.0 * k4 * r4 * r2;
        const double fx = x * rad + p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y - xd;
        const double fy = y * rad + p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y - yd;
        if (!std::isfinite(fx) || !std::isfinite(fy))
            return false;

        const double j00 = rad + 2.0 * x * x * drad + 6.0 * p1 * x + 2.0 * p2 * y;
        const double j01 = 2.0 * x * y * drad + 2.0 * p1 * y + 2.0 * p2 * x;
        const double j10 = 2.0 * x * y * drad + 2.0 * p2 * x + 2.0 * p1 * y;
        const double j11 = rad + 2.0 * y * y * drad + 2.0 * p1 * x + 6.0 * p2 * y;
        const double det = j00 * j11 - j01 * j10;
        if (!std::isfinite(det) || std::abs(det) < 1e-15)
            return false;

        const double dx = (j11 * fx - j01 * fy) / det;
        const double dy = (-j10 * fx + j00 * fy) / det;
        x -= dx;
        y -= dy;
        if (!std::isfinite(x) || !std::isfinite(y))
            return false;
        if (std::max(std::abs(dx), std::abs(dy)) < 1e-11)
            break;
    }

    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2 + k4 * r4 * r4;
    const double resX = x * rad + p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y - xd;
    const double resY = y * rad + p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y - yd;
    if (!std::isfinite(resX) || !std::isfinite(resY) || std::max(std::abs(resX), std::abs(resY)) > 1e-6)
        return false;

    u_rect = f * x + 0.5 * static_cast<double>(width);
    v_rect = f * y + 0.5 * static_cast<double>(height);
    return std::isfinite(u_rect) && std::isfinite(v_rect);
}

bool CalibrationSet::resolve(const std::string& imageName, int width, int height, CameraCalibration& out) const
{
    int idx = -1;
    const std::string norm = normalizePathKey(imageName);
    auto it = pathToSensor.find(norm);
    if (it != pathToSensor.end())
    {
        idx = it->second;
    }
    else
    {
        const std::filesystem::path p(norm);
        const std::string fname = toLowerCopy(p.filename().string());
        auto itName = nameToSensor.find(fname);
        if (itName != nameToSensor.end())
        {
            idx = itName->second;
        }
        else
        {
            const std::string stem = toLowerCopy(p.stem().string());
            auto itStem = stemToSensor.find(stem);
            if (itStem != stemToSensor.end())
                idx = itStem->second;
        }
    }

    if (idx < 0 && sensors.size() == 1)
        idx = 0;

    if (idx < 0 || idx >= static_cast<int>(sensors.size()))
        return false;

    const CameraCalibration& cand = sensors[idx];
    if (!cand.valid() || cand.width != width || cand.height != height)
        return false;
    out = cand;
    return true;
}

CalibrationSet loadCalibrationFile(const std::string& path)
{
    const std::string ext = toLowerCopy(std::filesystem::path(path).extension().string());
    if (ext == ".xml")
        return loadBlocksExchangeXml(path);
    if (ext == ".json")
        return loadJsonCalibration(path);
    throw std::runtime_error("Unsupported calibration file extension (expected .xml or .json): " + path);
}

void undistortImageLines(const cv::Mat& rawLines, const CameraCalibration& calib, cv::Mat& outLines)
{
    if (rawLines.empty())
    {
        outLines = cv::Mat();
        return;
    }
    if (rawLines.type() != CV_32FC1 || rawLines.cols < 4)
        throw std::invalid_argument("Expected CV_32FC1 image lines with at least 4 columns");

    std::vector<RectSegment> segments;
    segments.reserve(static_cast<size_t>(rawLines.rows));
    for (int r = 0; r < rawLines.rows; ++r)
    {
        const float* row = rawLines.ptr<float>(r);
        emitUndistortedSegment(calib, row[0], row[1], row[2], row[3], 0, segments);
    }

    if (segments.empty())
    {
        outLines = cv::Mat(0, 7, CV_32FC1);
        return;
    }

    outLines.create(static_cast<int>(segments.size()), 7, CV_32FC1);
    for (size_t i = 0; i < segments.size(); ++i)
    {
        const RectSegment& seg = segments[i];
        float* dst = outLines.ptr<float>(static_cast<int>(i));
        dst[0] = seg.x1;
        dst[1] = seg.y1;
        dst[2] = seg.x2;
        dst[3] = seg.y2;
        dst[4] = 0.5f * (seg.x1 + seg.x2);
        dst[5] = 0.5f * (seg.y1 + seg.y2);
        dst[6] = std::hypot(seg.x2 - seg.x1, seg.y2 - seg.y1);
    }
}
