#ifndef HELPERS_HPP
#define HELPERS_HPP

#ifndef __OPENCL_C_VERSION__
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
    using std::floor;
    using std::fabs;
#else
    #include "clMath.hpp"
#endif

//Make fuctions containing vector types usable on host and device
#ifdef __OPENCL_C_VERSION__
typedef float cl_float;
typedef float2 cl_float2;
typedef float3 cl_float3;
typedef float4 cl_float4;
typedef int cl_int;
typedef int2 cl_int2;
typedef int3 cl_int3;
typedef int4 cl_int4;
typedef uint cl_uint;
#endif

#ifndef __OPENCL_C_VERSION__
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

//################################# Host Only functions #################################

inline float sign(float v)
{
    if (v > 0.f) return 1.f;
    if (v < 0.f) return -1.f;
    return 0.f;
}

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
        if(!isnan(data[i])) maxVal = isnan(maxVal) ? data[i] : max(maxVal, data[i]);
        if(!isnan(data[i])) minVal = isnan(minVal) ? data[i] : min(minVal, data[i]);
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

#endif

//################################# Host AND Device functions #################################
// The host accesses vector components through the s array (see math.hpp)

inline float truncateDerivative(cl_float dev, cl_float threshold)
{
    return threshold < fabs(dev) ? threshold * sign(dev) : dev;
}

inline bool isValidDepth(cl_float v, cl_float depthTrunc)
{
    return !(isnan(v) || v <= 0.01f || v > depthTrunc);
}

inline cl_float3 convertVoxelGlobal(cl_float3 point, cl_uint volumeRes, cl_float volumeSize)
{
    // Calculate size of one voxel
    float voxelSize = volumeSize / volumeRes;
    return (point * voxelSize) - volumeSize / 2;
}

inline cl_float3 convertGlobalVoxel(cl_float3 point, cl_uint volumeRes, cl_float volumeSize)
{
    // Calculate size of one voxel
    float voxelSize = volumeSize / volumeRes;
    return (point + volumeSize / 2) / voxelSize;
}

inline cl_float2 projectPoint(cl_float3 vert, float3x3 k)
{
    // Project to pixel space
#ifdef __OPENCL_C_VERSION__
    cl_float3 tmp = mulMV3(k, vert);
    return (cl_float2){tmp.x / tmp.z, tmp.y / tmp.z};
#else
    cl_float3 tmp = k * vert;
    return cl_float2{{tmp.s[0] / tmp.s[2], tmp.s[1] / tmp.s[2]}};
#endif
}

inline cl_int3 getVoxelCoords(const cl_float3 pos, const cl_uint volumeRes, const cl_float volumeSize)
{
    float voxelSize = volumeSize / volumeRes;
    cl_float3 p = pos + volumeSize / 2;
#ifdef __OPENCL_C_VERSION__
    return (cl_int3){(cl_int)floor(p.x / voxelSize), (cl_int)floor(p.y / voxelSize), (cl_int)floor(p.z / voxelSize)};
#else
    return cl_int3{{(cl_int)floor(p.s[0] / voxelSize), (cl_int)floor(p.s[1] / voxelSize), (cl_int)floor(p.s[2] / voxelSize)}};
#endif
}

//################################# Device Only functions #################################

#ifdef __OPENCL_C_VERSION__
inline bool getDepthAndColor(float2 p, __global const float* d_depthMap, __global const float* d_colorMap, uint w, uint h, float* depth, float3* color)
{
    // use depth value of nearest neighbour
    int px = (int)floor(p.x + 0.5f);
    int py = (int)floor(p.y + 0.5f);
    if(px < 0 || py < 0 || px >= (int)w || py >= (int)h) return false;
    *depth = d_depthMap[px + py * w];
    if(isnan(*depth)) return false;
    if(*depth <= 0.f) return false;
    uint nPixels = w*h;
    // Using this access pattern since "->" is not accepted by the AMD compiler
    (*color).x = d_colorMap[px + py * w];
    (*color).y = d_colorMap[px + py * w + nPixels];
    (*color).z = d_colorMap[px + py * w + nPixels * 2];
    return true;
}

inline float loadTSDFValue(__global const float* d_valuesTSDF, const uint3 pos, const uint volumeRes)
{
  return d_valuesTSDF[pos.x + volumeRes * (pos.y + volumeRes * pos.z)];
}

inline float3 loadTSDFColor(__global const float* d_colorTSDF, const uint3 pos, const uint volumeRes)
{
  uint idxX = pos.x + volumeRes * (pos.y + volumeRes * pos.z);
  uint idxY = idxX + volumeRes * volumeRes * volumeRes;
  uint idxZ = idxY + volumeRes * volumeRes * volumeRes;
  return (float3){d_colorTSDF[idxX], d_colorTSDF[idxY], d_colorTSDF[idxZ]};
}

// Trilinear interpolation of the TSDF. Unobserved voxels are NaN.
// skipUnobserved = true: unobserved corners are ignored and the weights of the observed corners
//   are renormalized, so unobserved voxels neither invalidate nor bias the result. NaN is only
//   returned if no corner was observed.
// skipUnobserved = false: NaN is returned as soon as a corner with nonzero weight is unobserved.
// Requires point + 1 < volumeRes on every axis.
inline float trilinearTSDFValues(__global const float* d_valuesTSDF, float3 point, const cl_uint volumeRes, bool skipUnobserved)
{
    uint3 floored = (uint3){(uint)point.x, (uint)point.y, (uint)point.z};
    float3 posInside = point - (float3){(float)floored.x, (float)floored.y, (float)floored.z};

    float sum = 0.f;
    float weightSum = 0.f;
    for (uint dz = 0; dz < 2; ++dz)
    {
        for (uint dy = 0; dy < 2; ++dy)
        {
            for (uint dx = 0; dx < 2; ++dx)
            {
                float weight = (dx ? posInside.x : 1.f - posInside.x) * (dy ? posInside.y : 1.f - posInside.y) * (dz ? posInside.z : 1.f - posInside.z);
                if (weight <= 0.f) continue;
                float value = loadTSDFValue(d_valuesTSDF, floored + (uint3){dx, dy, dz}, volumeRes);
                if (isnan(value))
                {
                    if (!skipUnobserved) return NAN;
                    continue;
                }
                sum += weight * value;
                weightSum += weight;
            }
        }
    }
    return weightSum > 0.f ? sum / weightSum : NAN;
}

// Trilinear interpolation of the colors of the observed voxels (see trilinearTSDFValues)
inline float3 trilinearTSDFColors(__global const float* d_colorTSDF, __global const float* d_valuesTSDF, float3 point, const cl_uint volumeRes)
{
    uint3 floored = (uint3){(uint)point.x, (uint)point.y, (uint)point.z};
    float3 posInside = point - (float3){(float)floored.x, (float)floored.y, (float)floored.z};

    float3 sum = (float3){0.f, 0.f, 0.f};
    float weightSum = 0.f;
    for (uint dz = 0; dz < 2; ++dz)
    {
        for (uint dy = 0; dy < 2; ++dy)
        {
            for (uint dx = 0; dx < 2; ++dx)
            {
                float weight = (dx ? posInside.x : 1.f - posInside.x) * (dy ? posInside.y : 1.f - posInside.y) * (dz ? posInside.z : 1.f - posInside.z);
                if (weight <= 0.f) continue;
                uint3 corner = floored + (uint3){dx, dy, dz};
                if (isnan(loadTSDFValue(d_valuesTSDF, corner, volumeRes))) continue;
                sum += weight * loadTSDFColor(d_colorTSDF, corner, volumeRes);
                weightSum += weight;
            }
        }
    }
    return weightSum > 0.f ? sum / weightSum : (float3){0.f, 0.f, 0.f};
}

inline float3 safeLoadColor(__global const float* d_colorTSDF, __global const float* d_valuesTSDF, const cl_float3 pos, const cl_uint volumeRes, const cl_float volumeSize)
{
    //return zero vector if position is out of volume bounds
    if(pos.x <= 0 || pos.x + 1 >= volumeRes || pos.y <= 0 || pos.y + 1 >= volumeRes || pos.z <= 0 || pos.z + 1 >= volumeRes) return (float3){0, 0, 0};
    return trilinearTSDFColors(d_colorTSDF, d_valuesTSDF, pos, volumeRes);
}

inline float safeLoadTSDF(__global const float* d_valuesTSDF, const float3 pos, const cl_uint volumeRes, bool skipUnobserved)
{
    //return NaN if out of or on bounds
    if(pos.x <= 0 || pos.x + 1 >= volumeRes || pos.y <= 0 || pos.y + 1 >= volumeRes || pos.z <= 0 || pos.z + 1 >= volumeRes) return NAN;
    return trilinearTSDFValues(d_valuesTSDF, pos, volumeRes, skipUnobserved);
}
#endif
#endif
