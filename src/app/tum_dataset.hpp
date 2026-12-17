#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "kinfu/input_frame.hpp"

namespace kinfu::app {

// Reads an association file of the TUM RGB-D benchmark. Every non empty line that does not
// start with '#' must have the format
//   <pose time> tx ty tz qx qy qz qw <depth time> <depth file> <color time> <color file>
// as written by data/downloadFreiburg.py. File names are relative to the input folder.
class TumDataset
{
    private:
        std::string inputFolder;
        std::vector<std::string> inputLines;
        cv::Mat currDepth;
        cv::Mat currColor;
        Eigen::Matrix4f currPos;
        std::string currDepthTimestamp;
        std::size_t currentLineNumber;
        bool hasFrame;
        void checkFrameLoaded() const;
    public:
        // Raw depth units per metre of the depth images
        static constexpr float kDepthScale = 5000.f;

        TumDataset(const std::string& inputFolder, const std::string& inputFilename);
        // Loads the given frame. Throws if the index is out of range, the line is malformed
        // or an image can not be read. Returns true on success.
        bool fetchData(std::size_t lineNumber);
        // The images as read: depth CV_16UC1 in units of 1 / kDepthScale metres, 0 where there is
        // no measurement, colors CV_8UC3 in BGR order
        cv::Mat currentDepth();
        cv::Mat currentColor();
        // A view of both images, valid until the next fetchData
        DepthFrameView currentFrame();
        Eigen::Matrix4f currentPos();
        // Timestamp of the depth image in seconds as written in the association file. It
        // identifies the frame in trajectory files.
        std::string currentDepthTimestamp();
        std::size_t size();
        std::size_t currentLine();
        ~TumDataset();
};

} // namespace kinfu::app
