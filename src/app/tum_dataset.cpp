#include "tum_dataset.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/imgcodecs.hpp>

namespace kinfu::app {
namespace {

// A finite number: from_chars also reads "inf" and "nan"
double parseNumber(const std::string& text)
{
    double value = 0.;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size())
        throw std::runtime_error("\"" + text + "\" is not a number");
    if (!std::isfinite(value))
        throw std::runtime_error("\"" + text + "\" is not a finite number");
    return value;
}

// The pose of the fields tx ty tz qx qy qz qw. The quaternion need not be normalized.
Eigen::Isometry3d parsePose(std::span<const std::string, 7> fields)
{
    // Eigen expects (w, x, y, z)
    Eigen::Quaterniond rotation(parseNumber(fields[6]), parseNumber(fields[3]), parseNumber(fields[4]),
                                parseNumber(fields[5]));
    if (!(rotation.norm() > 0.))
        throw std::runtime_error("the rotation quaternion is zero");
    // normalize() would divide by an infinite norm and return zero
    if (!std::isfinite(rotation.norm()))
        throw std::runtime_error("the rotation quaternion is too long to be normalized");
    rotation.normalize();

    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = rotation.toRotationMatrix();
    pose.translation() = Eigen::Vector3d(parseNumber(fields[0]), parseNumber(fields[1]), parseNumber(fields[2]));
    return pose;
}

cv::Mat readImage(const std::filesystem::path& path, int flags)
{
    cv::Mat image = cv::imread(path.string(), flags);
    if (image.empty())
        throw std::runtime_error("Unable to read the image " + path.string());
    return image;
}

} // namespace

DepthFrameView TumFrame::view() const
{
    // imread returns continuous images
    const std::size_t pixels = depth.total();
    const std::span<const std::uint16_t> rawDepth(depth.ptr<std::uint16_t>(), pixels);
    const std::span<const std::uint8_t> colors(bgr.ptr<std::uint8_t>(), 3 * pixels);
    return {rawDepth, depthScale, colors, depth.cols, depth.rows};
}

TumDataset::TumDataset(const std::filesystem::path& folder, const std::filesystem::path& associationFile,
                       float depthScale)
    : folder_(folder), depthScale_(depthScale)
{
    if (!(depthScale > 0.f && std::isfinite(depthScale)))
        throw std::invalid_argument("TumDataset: the depth scale must be positive and finite");
    const std::filesystem::path path = folder / associationFile;
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Unable to read input file " + path.string());

    std::size_t lineNumber = 0;
    for (std::string line; std::getline(file, line);) {
        ++lineNumber;
        // Splitting at whitespace also drops the carriage returns of Windows line endings
        std::istringstream words(line);
        std::vector<std::string> fields;
        for (std::string word; words >> word;)
            fields.push_back(word);
        if (fields.empty() || fields[0].starts_with('#'))
            continue;

        try {
            if (fields.size() != 12)
                throw std::runtime_error("expected 12 fields, found " + std::to_string(fields.size()));
            entries_.push_back({fields[8], fields[9], fields[11], parsePose(std::span(fields).subspan<1, 7>())});
        } catch (const std::runtime_error& error) {
            throw std::runtime_error("Malformed line " + std::to_string(lineNumber) + " of " + path.string() + ": " +
                                     error.what());
        }
    }
}

TumFrame TumDataset::frame(std::size_t index) const
{
    if (index >= entries_.size())
        throw std::out_of_range("Frame " + std::to_string(index) + " requested, but the association file lists " +
                                std::to_string(entries_.size()) + " frames");
    const Entry& entry = entries_[index];

    // See https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats
    const std::filesystem::path depthPath = folder_ / entry.depthFile;
    cv::Mat depth = readImage(depthPath, cv::IMREAD_ANYDEPTH | cv::IMREAD_ANYCOLOR);
    if (depth.type() != CV_16UC1)
        throw std::runtime_error("The depth image " + depthPath.string() + " is not a single channel 16-bit image");
    const std::filesystem::path colorPath = folder_ / entry.colorFile;
    cv::Mat bgr = readImage(colorPath, cv::IMREAD_COLOR);
    if (bgr.size() != depth.size())
        throw std::runtime_error("The color image " + colorPath.string() + " and the depth image " +
                                 depthPath.string() + " differ in size");

    return {entry.depthTimestamp, std::move(depth), std::move(bgr), depthScale_, entry.T_world_camera};
}

} // namespace kinfu::app
