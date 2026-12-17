#ifndef HELPERS_HPP
#define HELPERS_HPP

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include "math.hpp"
#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif
using std::isnan;

//helper that checks for opencl-errors. The call is evaluated exactly once.
inline void checkOpenclCall(cl_int error, const char* file, int line)
{
    if (error != CL_SUCCESS) {
        std::ostringstream ss;
        ss << file << ", line " << line << ": OpenCL error " << error;
        throw std::runtime_error(ss.str());
    }
}
#define CHECK_OPENCL_CALL(call) checkOpenclCall((call), __FILE__, __LINE__)

// OpenCV image handling: converts an interleaved image (BGR order for color images)
// into separate channel planes in reversed (RGB) order
inline void layer(cl_float* dst, const float* src, cl_uint w, cl_uint h, cl_uint nc)
{
    for (cl_uint c = 0; c < nc; ++c)
    {
        size_t cOffset = (size_t)w*h*c;
        for (cl_uint y = 0; y < h; ++y)
        {
            for (cl_uint x = 0; x < w; ++x)
            {
                size_t posFlattened = x + (size_t)w*y;
                dst[posFlattened + cOffset] = (cl_float)src[nc * posFlattened + nc - 1 - c];
            }
        }
    }
}

inline void layer(cl_float* dst, const cv::Mat& src)
{
    if (src.depth() != CV_32F || !src.isContinuous())
        throw std::invalid_argument("layer: expected a continuous CV_32F image");
    layer(dst, (const float*)src.data, src.cols, src.rows, src.channels());
}

// Inverse of layer()
inline void interleave(float* dst, const cl_float* src, cl_uint w, cl_uint h, cl_uint nc)
{
    for (cl_uint c = 0; c < nc; ++c)
    {
        size_t cOffset = (size_t)w*h*c;
        for (cl_uint y = 0; y < h; ++y)
        {
            for (cl_uint x = 0; x < w; ++x)
            {
                size_t posFlattened = x + (size_t)w*y;
                dst[nc * posFlattened + nc - 1 - c] = static_cast<float>(src[posFlattened + cOffset]);
            }
        }
    }
}

inline void interleave(cv::Mat& dst, const cl_float *src)
{
    if (dst.depth() != CV_32F || !dst.isContinuous())
        throw std::invalid_argument("interleave: expected a continuous CV_32F image");
    interleave((float*)dst.data, src, dst.cols, dst.rows, dst.channels());
}

inline void displayImage(const cv::Mat &image, const std::string winname, cl_uint x, cl_uint y)
{
    cv::namedWindow(winname, cv::WINDOW_AUTOSIZE);
    cv::moveWindow(winname, x, y);
    cv::imshow(winname, image);
}

inline void calcMinMax(const cl_float* data, cl_uint w, cl_uint h, cl_uint nc, cl_float& minVal, cl_float& maxVal)
{
    maxVal = NAN;
    minVal = NAN;
    for (size_t i = 0; i < (size_t)w * h * nc; ++i)
    {
        if(!isnan(data[i])) maxVal = isnan(maxVal) ? data[i] : std::max(maxVal, data[i]);
        if(!isnan(data[i])) minVal = isnan(minVal) ? data[i] : std::min(minVal, data[i]);
    }
}

inline void show3DData(const cl_float* data, cl_uint w, cl_uint h, const char* winname, cl_uint x, cl_uint y)
{
  cl_float maxValue;
  cl_float minValue;
  calcMinMax(data, w, h, 3, minValue, maxValue);
  cv::Mat mData(h, w, CV_32FC3);
  interleave(mData, data);
  //Avoid division by zero for constant or completely invalid images
  if (isnan(minValue) || !(maxValue > minValue))
      mData = cv::Scalar::all(0);
  else
      mData = (mData - minValue) / (maxValue - minValue);
  displayImage(mData, winname, x, y);
}

// Centroid of all valid (non NaN) vertices. Returns the origin if there is no valid vertex.
inline cl_float3 calculateCentroid(const cl_float* vertexMap, cl_uint w, cl_uint h)
{
    double sum[3] = {0.0, 0.0, 0.0};
    size_t counter = 0;
    const size_t nPixels = (size_t)w * h;
    for (size_t i = 0; i < nPixels; ++i) {
        float vx = vertexMap[i];
        float vy = vertexMap[i + nPixels];
        float vz = vertexMap[i + nPixels * 2];
        if (!isnan(vx) && !isnan(vy) && !isnan(vz)) {
            sum[0] += vx;
            sum[1] += vy;
            sum[2] += vz;
            ++counter;
        }
    }
    if (counter == 0)
        return cl_float3{{0.f, 0.f, 0.f}};
    return cl_float3{{(cl_float)(sum[0] / counter), (cl_float)(sum[1] / counter), (cl_float)(sum[2] / counter)}};
}

// The rule of isValidDepth in cl/common.cl: measured depths up to and including depthTrunc
// are valid, NaN and depths of 1 cm or less are not
inline bool isValidDepth(float v, float depthTrunc)
{
    return !(isnan(v) || v <= 0.01f || v > depthTrunc);
}

#endif
