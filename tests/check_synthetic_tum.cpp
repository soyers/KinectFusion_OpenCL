// Checks a sequence written by make_synthetic_tum against reference values, so that a change of
// the generated input of the end-to-end tests is noticed, see golden/README.md.
//
//   check_synthetic_tum <dataset dir> <reference dir>
//   check_synthetic_tum --write <dataset dir> <reference dir>
//
// The reference directory contains
//   groundtruth.txt, rgbd_assoc_poses.txt  copies of the text files of the reference sequence
//   images.txt                             statistics of every image, see writeImageStatistics
//   tolerances.txt                         the largest allowed differences as "key value" lines:
//     pose_value        of a value of a pose (tx ty tz qx qy qz qw) in the text files
//     depth_block_sums  of a depth image: the sum over its 8 x 8 blocks of the absolute
//                       differences of the block sums, in depth units (1/5000 m)
//     color_value       of a color image: of a channel of a color, each color is matched with
//                       the closest color of the reference
//     color_count       of a color image: of the number of pixels of a color
// Everything else must match exactly: the lines, timestamps and file names of the text files,
// the number of valid depth pixels and the number of colors. The largest differences are
// printed together with the tolerances, the exit code is 0 if all of them are within the
// tolerances. --write replaces the reference values, not the tolerances, with those of the
// sequence.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>

namespace {

const char* const kTextFiles[] = {"groundtruth.txt", "rgbd_assoc_poses.txt"};
const int kBlocks = 8;   // blocks per image side for the depth block sums

std::vector<std::string> readLines(const std::filesystem::path& path)
{
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Unable to read " + path.string());
    std::vector<std::string> lines;
    for (std::string line; std::getline(file, line);)
        lines.push_back(line);
    return lines;
}

std::vector<std::string> fields(const std::string& line)
{
    std::istringstream stream(line);
    std::vector<std::string> result;
    for (std::string field; stream >> field;)
        result.push_back(field);
    return result;
}

std::map<std::string, double> readTolerances(const std::filesystem::path& path)
{
    std::map<std::string, double> tolerances;
    for (const std::string& line : readLines(path)) {
        if (line.empty() || line[0] == '#')
            continue;
        const std::vector<std::string> keyValue = fields(line);
        if (keyValue.size() != 2)
            throw std::runtime_error(path.string() + ": malformed line: " + line);
        tolerances[keyValue[0]] = std::stod(keyValue[1]);
    }
    return tolerances;
}

double tolerance(const std::map<std::string, double>& tolerances, const std::string& key)
{
    const auto it = tolerances.find(key);
    if (it == tolerances.end())
        throw std::runtime_error("No tolerance for " + key);
    return it->second;
}

// Prints the largest difference of a quantity and whether it is within its tolerance
bool report(const std::string& what, double difference, double tolerance, const std::string& where = "")
{
    const bool ok = difference <= tolerance;
    std::cout << what << " " << difference << where << " (tolerance " << tolerance << ")" << (ok ? "" : " EXCEEDED")
              << "\n";
    return ok;
}

// The poses are float values printed with 7 decimals, below the rounding noise of float at their
// magnitude, so they are compared with a tolerance. Everything else must match exactly.
bool compareTextFile(const std::string& name, const std::filesystem::path& dataset,
                     const std::filesystem::path& reference, double poseTolerance)
{
    const std::vector<std::string> expected = readLines(reference / name);
    const std::vector<std::string> actual = readLines(dataset / name);
    if (actual.size() != expected.size()) {
        std::cout << name << ": " << actual.size() << " lines instead of " << expected.size() << " DIFFERS\n";
        return false;
    }
    double largest = 0.0;
    std::size_t largestLine = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const std::vector<std::string> e = fields(expected[i]);
        const std::vector<std::string> a = fields(actual[i]);
        const bool comment = !expected[i].empty() && expected[i][0] == '#';
        if (a.size() != e.size() || (comment && actual[i] != expected[i])) {
            std::cout << name << ": line " << i + 1 << " is '" << actual[i] << "' instead of '" << expected[i]
                      << "' DIFFERS\n";
            return false;
        }
        for (std::size_t f = 0; f < e.size() && !comment; ++f) {
            if (f >= 1 && f <= 7) {
                const double difference = std::fabs(std::stod(a[f]) - std::stod(e[f]));
                if (difference > largest) {
                    largest = difference;
                    largestLine = i + 1;
                }
            } else if (a[f] != e[f]) {
                std::cout << name << ": field " << f + 1 << " of line " << i + 1 << " is '" << a[f] << "' instead of '"
                          << e[f] << "' DIFFERS\n";
                return false;
            }
        }
    }
    return report(name + ": largest difference of a pose value", largest, poseTolerance,
                  largestLine ? " in line " + std::to_string(largestLine) : "");
}

// The files of the depth and color images, from the association file of the sequence
std::vector<std::pair<std::string, std::string>> imageFiles(const std::filesystem::path& dataset)
{
    std::vector<std::pair<std::string, std::string>> files;
    for (const std::string& line : readLines(dataset / "rgbd_assoc_poses.txt")) {
        if (line.empty() || line[0] == '#')
            continue;
        const std::vector<std::string> f = fields(line);
        if (f.size() != 12)
            throw std::runtime_error("rgbd_assoc_poses.txt: malformed line: " + line);
        files.emplace_back(f[9], f[11]);
    }
    return files;
}

cv::Mat readImage(const std::filesystem::path& path, int type)
{
    const cv::Mat image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    if (image.empty() || image.type() != type)
        throw std::runtime_error("Unable to read " + path.string() + " or unexpected type");
    return image;
}

// Statistics of a depth image: the number of valid pixels (depth > 0) and the sums of the depth
// units over 8 x 8 blocks, row by row. A pixel whose depth is rounded the other way changes one
// block sum by 1, a pixel at the silhouette of a sphere that hits the other surface by the depth
// step between them; a different pose or scene changes the sums by far more.
std::vector<std::int64_t> depthStatistics(const cv::Mat& depth)
{
    std::vector<std::int64_t> statistics(1 + kBlocks * kBlocks, 0);
    for (int v = 0; v < depth.rows; ++v)
        for (int u = 0; u < depth.cols; ++u) {
            const std::uint16_t d = depth.at<std::uint16_t>(v, u);
            if (d == 0)
                continue;
            ++statistics[0];
            statistics[1 + (v * kBlocks / depth.rows) * kBlocks + u * kBlocks / depth.cols] += d;
        }
    return statistics;
}

// Statistics of a color image: the number of pixels of every color (B, G, R). The scene has a few
// constant colors, so a pixel at a silhouette that hits the other surface moves one pixel from
// one color to another.
using Color = std::array<int, 3>;
std::map<Color, std::int64_t> colorStatistics(const cv::Mat& color)
{
    std::map<Color, std::int64_t> counts;
    for (int v = 0; v < color.rows; ++v)
        for (int u = 0; u < color.cols; ++u) {
            const cv::Vec3b c = color.at<cv::Vec3b>(v, u);
            ++counts[Color{c[0], c[1], c[2]}];
        }
    return counts;
}

std::string depthLine(const std::string& file, const std::vector<std::int64_t>& statistics)
{
    std::ostringstream line;
    line << file << " valid " << statistics[0] << " blocks";
    for (std::size_t i = 1; i < statistics.size(); ++i)
        line << " " << statistics[i];
    return line.str();
}

std::string colorLine(const std::string& file, const std::map<Color, std::int64_t>& counts)
{
    std::ostringstream line;
    line << file << " colors";
    for (const auto& [color, count] : counts)
        line << " " << color[0] << "," << color[1] << "," << color[2] << ":" << count;
    return line.str();
}

// Parses the entries "B,G,R:count" of a line of images.txt, starting with the third field
std::map<Color, std::int64_t> parseColors(const std::vector<std::string>& line)
{
    std::map<Color, std::int64_t> counts;
    for (std::size_t i = 2; i < line.size(); ++i) {
        Color color;
        long long count = 0;
        if (std::sscanf(line[i].c_str(), "%d,%d,%d:%lld", &color[0], &color[1], &color[2], &count) != 4)
            throw std::runtime_error("images.txt: malformed color " + line[i]);
        counts[color] = count;
    }
    return counts;
}

// One line per image: "<depth file> valid <n> blocks <64 sums>" and "<color file> colors <B,G,R>:<count>..."
void writeImageStatistics(const std::filesystem::path& dataset, std::ostream& out)
{
    out << "# Statistics of the images, written by check_synthetic_tum --write, see ../README.md\n";
    for (const auto& [depthFile, colorFile] : imageFiles(dataset)) {
        out << depthLine(depthFile, depthStatistics(readImage(dataset / depthFile, CV_16UC1))) << "\n";
        out << colorLine(colorFile, colorStatistics(readImage(dataset / colorFile, CV_8UC3))) << "\n";
    }
}

bool compareImages(const std::filesystem::path& dataset, const std::filesystem::path& reference,
                   const std::map<std::string, double>& tolerances)
{
    std::map<std::string, std::vector<std::string>> expected;
    for (const std::string& line : readLines(reference / "images.txt")) {
        if (line.empty() || line[0] == '#')
            continue;
        std::vector<std::string> f = fields(line);
        expected[f.at(0)] = f;
    }
    const std::vector<std::pair<std::string, std::string>> files = imageFiles(dataset);
    if (expected.size() != 2 * files.size()) {
        std::cout << "images.txt: statistics of " << expected.size() << " images, the sequence has " << 2 * files.size()
                  << " DIFFERS\n";
        return false;
    }
    bool ok = true;
    for (const auto& [depthFile, colorFile] : files) {
        if (!expected.count(depthFile) || !expected.count(colorFile)) {
            std::cout << depthFile << ", " << colorFile << ": no reference values DIFFERS\n";
            ok = false;
            continue;
        }
        const std::vector<std::string> depth =
            fields(depthLine(depthFile, depthStatistics(readImage(dataset / depthFile, CV_16UC1))));
        const std::vector<std::string>& depthReference = expected[depthFile];
        if (depth.size() != depthReference.size() || depth[2] != depthReference[2]) {
            std::cout << depthFile << ": " << depth[2] << " valid pixels instead of " << depthReference.at(2)
                      << " DIFFERS\n";
            ok = false;
        } else {
            double blockDifference = 0.0;
            for (std::size_t i = 4; i < depth.size(); ++i)
                blockDifference += std::fabs(std::stod(depth[i]) - std::stod(depthReference[i]));
            const bool blocks = report(depthFile + ": sum of the absolute differences of the block sums",
                                       blockDifference, tolerance(tolerances, "depth_block_sums"));
            ok = blocks && ok;
        }

        // The colors of the scene are float values times 255, two of them round to 8 bits from
        // exactly x.5 in float, so a color may change by 1. Every color is matched with the
        // reference color closest to it.
        const std::map<Color, std::int64_t> countsReference = parseColors(expected[colorFile]);
        const std::map<Color, std::int64_t> counts = colorStatistics(readImage(dataset / colorFile, CV_8UC3));
        double valueDifference = 0.0, countDifference = 0.0;
        std::vector<Color> matched;
        for (const auto& [color, count] : counts) {
            auto closest = countsReference.end();
            int closestDifference = 256;
            for (auto it = countsReference.begin(); it != countsReference.end(); ++it) {
                int difference = 0;
                for (int c = 0; c < 3; ++c)
                    difference = std::max(difference, std::abs(color[c] - it->first[c]));
                if (difference < closestDifference) {
                    closest = it;
                    closestDifference = difference;
                }
            }
            if (closest == countsReference.end())
                break;
            matched.push_back(closest->first);
            valueDifference = std::max(valueDifference, double(closestDifference));
            countDifference = std::max(countDifference, std::fabs(double(count - closest->second)));
        }
        std::sort(matched.begin(), matched.end());
        if (counts.size() != countsReference.size() || std::unique(matched.begin(), matched.end()) != matched.end() ||
            matched.size() != counts.size()) {
            std::cout << colorFile << ": " << counts.size() << " colors that do not match the "
                      << countsReference.size() << " colors of the reference DIFFERS\n";
            ok = false;
        } else {
            const bool values = report(colorFile + ": largest difference of a color value", valueDifference,
                                       tolerance(tolerances, "color_value"));
            const bool numbers = report(colorFile + ": largest difference of the number of pixels of a color",
                                        countDifference, tolerance(tolerances, "color_count"));
            ok = values && numbers && ok;
        }
    }
    return ok;
}

} // namespace

int main(int argc, char* argv[])
{
    const bool write = argc == 4 && std::string(argv[1]) == "--write";
    if (argc != 3 && !write) {
        std::cerr << "usage: " << argv[0] << " [--write] <dataset dir> <reference dir>" << std::endl;
        return 2;
    }
    const std::filesystem::path dataset(argv[argc - 2]);
    const std::filesystem::path reference(argv[argc - 1]);
    try {
        if (write) {
            std::filesystem::create_directories(reference);
            for (const char* name : kTextFiles)
                std::filesystem::copy_file(dataset / name, reference / name,
                                           std::filesystem::copy_options::overwrite_existing);
            std::ofstream images(reference / "images.txt");
            writeImageStatistics(dataset, images);
            if (!images.good())
                throw std::runtime_error("Unable to write " + (reference / "images.txt").string());
            std::cout << "wrote the reference values of " << dataset << " to " << reference << std::endl;
            return EXIT_SUCCESS;
        }
        const std::map<std::string, double> tolerances = readTolerances(reference / "tolerances.txt");
        bool ok = true;
        for (const char* name : kTextFiles)
            ok = compareTextFile(name, dataset, reference, tolerance(tolerances, "pose_value")) && ok;
        ok = compareImages(dataset, reference, tolerances) && ok;
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 2;
    }
}
