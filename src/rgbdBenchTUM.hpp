#ifndef RGBDBENCHTUM_HPP
#define RGBDBENCHTUM_HPP

#include <iostream>
#include <vector>
#include <string>
#include <fstream>

#include <Eigen/Dense>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif

// Reads an association file of the TUM RGB-D benchmark. Every non empty line that does not
// start with '#' must have the format
//   <pose time> tx ty tz qx qy qz qw <depth time> <depth file> <color time> <color file>
// as written by data/downloadFreiburg.py. File names are relative to the input folder.
class rgbdBenchTUM
{
    private:
        std::string inputFolder;
        std::vector<std::string> inputLines;
        cv::Mat currDepth;
        cv::Mat currColor;
        Eigen::Matrix4f currPos;
        std::string currDepthTimestamp;
        cl_uint currentLineNumber;
        bool hasFrame;
        void checkFrameLoaded() const;
    public:
        rgbdBenchTUM(const std::string& inputFolder, const std::string& inputFilename);
        // Loads the given frame. Throws if the index is out of range, the line is malformed
        // or an image can not be read. Returns true on success.
        bool fetchData(cl_uint lineNumber);
        cv::Mat currentDepth();
        cv::Mat currentColor();
        Eigen::Matrix4f currentPos();
        // Timestamp of the depth image in seconds as written in the association file. It
        // identifies the frame in trajectory files.
        std::string currentDepthTimestamp();
        cl_uint size();
        cl_uint currentLine();
        ~rgbdBenchTUM();
};
#endif
