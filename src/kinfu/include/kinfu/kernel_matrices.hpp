#pragma once

#include <CL/cl.h>
#include <Eigen/Core>

namespace kinfu {

// Matrices as kernel arguments, row by row, in the layout of float3x3 and float4x4 in
// kernels/common.cl. A row of float3x3 is a cl_float3, which has the size of a cl_float4: its
// fourth component is padding.
struct float3x3
{
   cl_float3 m0; //Row 1
   cl_float3 m1; //Row 2
   cl_float3 m2; //Row 3
};

struct float4x4
{
   cl_float4 m0; //Row 1
   cl_float4 m1; //Row 2
   cl_float4 m2; //Row 3
   cl_float4 m3; //Row 4
};

// Host code initializes and accesses the OpenCL vector types through their s array: the named
// components (x, y, z, w) are anonymous struct members, which standard C++ does not have, and
// CL/cl_platform.h omits them when GCC compiles without GNU extensions.

inline float3x3 convertEigen(const Eigen::Matrix3f& mat)
{
   float3x3 result;
   result.m0 = cl_float3{{mat(0, 0), mat(0, 1), mat(0, 2)}};
   result.m1 = cl_float3{{mat(1, 0), mat(1, 1), mat(1, 2)}};
   result.m2 = cl_float3{{mat(2, 0), mat(2, 1), mat(2, 2)}};
   return result;
}

inline float4x4 convertEigen(const Eigen::Matrix4f& value)
{
   float4x4 result;
   result.m0 = cl_float4{{value(0, 0), value(0, 1), value(0, 2), value(0, 3)}};
   result.m1 = cl_float4{{value(1, 0), value(1, 1), value(1, 2), value(1, 3)}};
   result.m2 = cl_float4{{value(2, 0), value(2, 1), value(2, 2), value(2, 3)}};
   result.m3 = cl_float4{{value(3, 0), value(3, 1), value(3, 2), value(3, 3)}};
   return result;
}

} // namespace kinfu
