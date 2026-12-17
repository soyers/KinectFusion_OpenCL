#pragma once

#include <CL/cl.h>
#include <Eigen/Core>

#include "kinfu/opencl_frame.hpp"

namespace kinfu {

void calculateVertexMap(OpenclFrame& clFrame, cl_mem& d_vertexMap, cl_mem& d_depthMap, const Eigen::Matrix3f& kInv, cl_float depthTrunc, cl_uint w, cl_uint h);
void calculateNormalMap(OpenclFrame& clFrame, cl_mem& d_normalMap, cl_mem& d_vertexMap, cl_float derivativeTrunc, cl_uint w, cl_uint h);
void integrateTSDF(OpenclFrame& clFrame, cl_mem& d_values, cl_mem& d_weights, cl_mem& d_colors, cl_mem& d_depthMap, cl_mem& d_colorImage, const Eigen::Matrix3f& k, const Eigen::Matrix4f& transInv, cl_float maxTrunc, cl_float minTrunc, cl_float maxWeight, cl_uint w, cl_uint h, cl_uint volumeRes, cl_float volumeSize);
void raycastTSDF(OpenclFrame& clFrame, cl_mem& d_vertexMap, cl_mem& d_normalMap, cl_mem& d_depthMap, cl_mem& d_colorMap, cl_mem& d_colorsTSDF, cl_mem& d_valuesTSDF, const Eigen::Matrix3f& kInv, const Eigen::Matrix4f& trans, const Eigen::Matrix4f& transInv, cl_uint w, cl_uint h, cl_uint volumeRes, cl_float volumeSize);

} // namespace kinfu
