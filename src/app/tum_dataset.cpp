#include "tum_dataset.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <Eigen/Geometry>
#include <boost/algorithm/string.hpp>
#include <opencv2/imgcodecs.hpp>

namespace kinfu::app {
namespace {

// An absolute file path is used as it is
std::string joinPath(const std::string& folder, const std::string& file)
{
    return (std::filesystem::path(folder) / file).string();
}

} // namespace

TumDataset::TumDataset(const std::string& inputFolder, const std::string& inputFilename)
    : inputFolder(inputFolder), currPos(Eigen::Matrix4f::Identity()), currentLineNumber(0), hasFrame(false)
{
    const std::string path = joinPath(inputFolder, inputFilename);
    std::ifstream inStream(path);
    if (!inStream.is_open()) throw std::runtime_error("Unable to read input file " + path);

    for (std::string currLn; std::getline(inStream, currLn);)
    {
        // Ignore Windows line endings, surrounding whitespace, blank lines and comments
        boost::algorithm::trim(currLn);
        if (currLn.empty() || currLn[0] == '#')
            continue;
        inputLines.push_back(currLn);
    }
}

bool TumDataset::fetchData(std::size_t lineNumber)
{
    if (lineNumber >= inputLines.size())
    {
        std::ostringstream ss;
        ss << "Frame " << lineNumber << " requested but the association file only has " << inputLines.size() << " frames";
        throw std::out_of_range(ss.str());
    }

    //Split line into parts divided by whitespace
    std::vector<std::string> parts;
    boost::split(parts, inputLines[lineNumber], boost::is_any_of(" \t"), boost::token_compress_on);

    if (parts.size() != 12)
    {
        std::ostringstream ss;
        ss << "Malformed line " << lineNumber << " in association file (expected 12 fields, got " << parts.size() << "): " << inputLines[lineNumber];
        throw std::runtime_error(ss.str());
    }

    //parts now contains:
    //[0]:       CameraPos timestamp,
    //[1,2,3]:   Translation,
    //[4,5,6,7]: Rotation Quaternion (qx, qy, qz, qw),
    //[8]:       DepthMap timestamp,
    //[9]:       DepthFile name,
    //[10]:      ColorMap timestamp,
    //[11]:       ColorFile name

    //Load Depth according to http://vision.in.tum.de/data/datasets/rgbd-dataset/file_formats
    const std::string depthPath = joinPath(inputFolder, parts[9]);
    cv::Mat depthImg = cv::imread(depthPath, cv::IMREAD_ANYDEPTH | cv::IMREAD_ANYCOLOR);
    if (depthImg.empty())
        throw std::runtime_error("Unable to read depth image " + depthPath);
    if (depthImg.channels() != 1 || depthImg.depth() != CV_16U)
        throw std::runtime_error("Depth image " + depthPath + " must be a single channel 16 bit image");

    //Load Color image
    const std::string colorPath = joinPath(inputFolder, parts[11]);
    cv::Mat colorImg = cv::imread(colorPath, cv::IMREAD_COLOR);
    if (colorImg.empty())
        throw std::runtime_error("Unable to read color image " + colorPath);
    if (colorImg.size() != depthImg.size())
        throw std::runtime_error("Color image " + colorPath + " and depth image " + depthPath + " differ in size");

    //Calculate camera position from translation and rotation quaternion
    //Eigen expects (w, x, y, z), the file contains (x, y, z, w)
    Eigen::Quaternionf rotation(std::stof(parts[7]), std::stof(parts[4]), std::stof(parts[5]), std::stof(parts[6]));
    if (!(rotation.norm() > 0.f))
        throw std::runtime_error("Invalid rotation quaternion in line: " + inputLines[lineNumber]);
    rotation.normalize();

    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
    pose.topLeftCorner<3, 3>() = rotation.toRotationMatrix();
    pose.topRightCorner<3, 1>() = Eigen::Vector3f(std::stof(parts[1]), std::stof(parts[2]), std::stof(parts[3]));

    currDepth = depthImg;
    currColor = colorImg;
    currPos = pose;
    currDepthTimestamp = parts[8];

    //Save current line number
    currentLineNumber = lineNumber;
    hasFrame = true;

    return true;
}

void TumDataset::checkFrameLoaded() const
{
    if (!hasFrame) throw std::logic_error("No frame loaded, call fetchData first");
}

cv::Mat TumDataset::currentDepth()
{
    checkFrameLoaded();
    return currDepth;
}

cv::Mat TumDataset::currentColor()
{
    checkFrameLoaded();
    return currColor;
}

DepthFrameView TumDataset::currentFrame()
{
    checkFrameLoaded();
    // imread returns continuous images
    const std::size_t pixels = currDepth.total();
    return {{currDepth.ptr<std::uint16_t>(), pixels}, kDepthScale, {currColor.ptr<std::uint8_t>(), 3 * pixels},
            currDepth.cols, currDepth.rows};
}

Eigen::Matrix4f TumDataset::currentPos()
{
    checkFrameLoaded();
    return currPos;
}

std::string TumDataset::currentDepthTimestamp()
{
    checkFrameLoaded();
    return currDepthTimestamp;
}

std::size_t TumDataset::size()
{
    return inputLines.size();
}

std::size_t TumDataset::currentLine()
{
    return currentLineNumber;
}

TumDataset::~TumDataset()
{
}

} // namespace kinfu::app
