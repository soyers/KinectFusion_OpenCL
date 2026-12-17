#ifndef MATH_HPP
#define MATH_HPP

#include <iostream>
#include <stdexcept>
#include <iomanip>
#include <cmath>
#include <cstdint>

#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif

#include <Eigen/Dense>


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

// The named components (x, y, z, w) of the OpenCL host vector types are anonymous struct
// members. Standard C++ has no anonymous structs and CL/cl_platform.h omits these members
// when GCC compiles without GNU extensions, so host code uses the s array instead.

inline cl_float3 convertEigen(const Eigen::Vector3f& vec)
{
   cl_float3 result = {{vec.x(), vec.y(), vec.z()}};
   return result;
}

inline Eigen::Vector3f convertEigen(const cl_float3& vec)
{
   Eigen::Vector3f result;
   result << vec.s[0], vec.s[1], vec.s[2];
   return result;
}

inline float3x3 convertEigen(const Eigen::Matrix3f& mat)
{
   float3x3 result;
   result.m0 = cl_float3{{mat(0, 0), mat(0, 1), mat(0, 2)}};
   result.m1 = cl_float3{{mat(1, 0), mat(1, 1), mat(1, 2)}};
   result.m2 = cl_float3{{mat(2, 0), mat(2, 1), mat(2, 2)}};
   return result;
}

inline Eigen::Matrix3f convertEigen(const float3x3& mat)
{
    Eigen::Matrix3f result;
    result << mat.m0.s[0], mat.m0.s[1], mat.m0.s[2],
              mat.m1.s[0], mat.m1.s[1], mat.m1.s[2],
              mat.m2.s[0], mat.m2.s[1], mat.m2.s[2];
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

inline Eigen::Matrix4f convertEigen(const float4x4& mat)
{
    Eigen::Matrix4f result;
    result << mat.m0.s[0], mat.m0.s[1], mat.m0.s[2], mat.m0.s[3],
              mat.m1.s[0], mat.m1.s[1], mat.m1.s[2], mat.m1.s[3],
              mat.m2.s[0], mat.m2.s[1], mat.m2.s[2], mat.m2.s[3],
              mat.m3.s[0], mat.m3.s[1], mat.m3.s[2], mat.m3.s[3];
    return result;
}

// Do not define cl_float3 operators sice cl_float3 is the same as cl_float4 (data alignment)
#define _MAKE_BINARY_OP(type, op, cop) \
  inline type##2 operator op(const type##2& a, const type##2& b) { return type##2{{a.s[0] op b.s[0], a.s[1] op b.s[1]}}; } \
  inline type##4 operator op(const type##4& a, const type##4& b) { return type##4{{a.s[0] op b.s[0], a.s[1] op b.s[1], a.s[2] op b.s[2], a.s[3] op b.s[3]}}; } \
  inline type##2& operator cop(type##2& a, const type##2& b) { return a = a op b; } \
  inline type##4& operator cop(type##4& a, const type##4& b) { return a = a op b; } \
  inline type##2 operator op(const type##2& a, type b) { return type##2{{a.s[0] op b, a.s[1] op b}}; } \
  inline type##4 operator op(const type##4& a, type b) { return type##4{{a.s[0] op b, a.s[1] op b, a.s[2] op b, a.s[3] op b}}; } \
  inline type##2 operator op(type a, const type##2& b) { return b op a; } \
  inline type##4 operator op(type a, const type##4& b) { return b op a; } \
  inline type##2& operator cop(type##2& a, type b) { return a = a op b; } \
  inline type##4& operator cop(type##4& a, type b) { return a = a op b; }
  
_MAKE_BINARY_OP(cl_float, +, +=)
_MAKE_BINARY_OP(cl_float, -, -=)
_MAKE_BINARY_OP(cl_float, *, *=)
_MAKE_BINARY_OP(cl_float, /, /=)
_MAKE_BINARY_OP(cl_int, +, +=)
_MAKE_BINARY_OP(cl_int, -, -=)
_MAKE_BINARY_OP(cl_int, *, *=)
_MAKE_BINARY_OP(cl_int, /, /=)
  
#undef _MAKE_BINARY_OP

//Define min and max on non vector types
inline cl_int min(const cl_int& a, const cl_int& b) {return a < b ? a : b;}
inline cl_float min(const cl_float& a, const cl_float b) {return a < b ? a : b;}
inline cl_int max(const cl_int& a, const cl_int b) {return a > b ? a : b;}
inline cl_float max(const cl_float& a, const cl_float b) {return a > b ? a : b;}

#define _MAKE_MINMAX(type, name) \
  inline type##2 name(const type##2& a, const type##2& b) { return type##2{{name(a.s[0], b.s[0]), name(a.s[1], b.s[1])}}; } \
  inline type##4 name(const type##4& a, const type##4& b) { return type##4{{name(a.s[0], b.s[0]), name(a.s[1], b.s[1]), name(a.s[2], b.s[2]), name(a.s[3], b.s[3])}}; }

_MAKE_MINMAX(cl_float, min)
_MAKE_MINMAX(cl_float, max)
_MAKE_MINMAX(cl_int, min)
_MAKE_MINMAX(cl_int, max)
  
#undef _MAKE_MINMAX

#define _MAKE_UNARY_OP(type) \
  inline type##2 operator-(const type##2& x) { return type##2{{-x.s[0], -x.s[1]}}; } \
  inline type##4 operator-(const type##4& x) { return type##4{{-x.s[0], -x.s[1], -x.s[2], -x.s[3]}}; } \
  inline type##2 operator+(const type##2& x) { return x; } \
  inline type##4 operator+(const type##4& x) { return x; }

_MAKE_UNARY_OP(cl_float)
_MAKE_UNARY_OP(cl_int)

#undef _MAKE_UNARY_OP

inline float dot(const cl_float4 a, const cl_float4 b)
{
  return a.s[0] * b.s[0] + a.s[1] * b.s[1] + a.s[2] * b.s[2] + a.s[3] * b.s[3];
}

// On the host cl_float3 is the same type as cl_float4 and arithmetic operators also
// modify the unused w component. All 3D operations must therefore ignore w explicitly.
inline float dot3(const cl_float3& a, const cl_float3& b)
{
  return a.s[0] * b.s[0] + a.s[1] * b.s[1] + a.s[2] * b.s[2];
}

inline cl_float3 operator*(const float3x3& mat, const cl_float3& vec)
{
  return cl_float3{{dot3(mat.m0, vec), dot3(mat.m1, vec), dot3(mat.m2, vec)}};
}

inline cl_float4 operator*(const float4x4& mat, const cl_float4& vec)
{
  return cl_float4{{dot(mat.m0, vec), dot(mat.m1, vec), dot(mat.m2, vec), dot(mat.m3, vec)}};
}

inline float length(const cl_float3& vec)
{
    return std::sqrt(dot3(vec, vec));
}

inline cl_float3 cross(const cl_float3& a, const cl_float3& b)
{
  return cl_float3{{a.s[1] * b.s[2] - a.s[2] * b.s[1], a.s[2] * b.s[0] - a.s[0] * b.s[2], a.s[0] * b.s[1] - a.s[1] * b.s[0]}};
}

inline cl_float3 normalize(const cl_float3& vec)
{
    float l = length(vec);
    return cl_float3{{vec.s[0] / l, vec.s[1] / l, vec.s[2] / l}};
}

inline cl_float3 transformVector(const float4x4 m, const cl_float3 v)
{
  cl_float4 r = {{v.s[0], v.s[1], v.s[2], 1}};
  r = m * r;
  return cl_float3{{r.s[0], r.s[1], r.s[2]}};
}

inline cl_float3 transformNormal(const float4x4& m, const cl_float3& v)
{
  float3x3 t;
  t.m0 = cl_float3{{m.m0.s[0], m.m0.s[1], m.m0.s[2]}};
  t.m1 = cl_float3{{m.m1.s[0], m.m1.s[1], m.m1.s[2]}};
  t.m2 = cl_float3{{m.m2.s[0], m.m2.s[1], m.m2.s[2]}};
  return normalize(t * normalize(v));
}

namespace detail
{
    struct ios_state_saver
    {
    private:
      std::ostream& m_stream;
      std::ios::fmtflags m_flags;
      
      ios_state_saver(const ios_state_saver&);
      ios_state_saver& operator=(const ios_state_saver&);
      
    public:
      explicit ios_state_saver(std::ostream& s) :
	      m_stream(s),
	      m_flags(s.flags())
      {
      }
      
      ~ios_state_saver()
      {
	    this->m_stream.flags(this->m_flags);
      }
    };
  
    inline std::ostream& write(std::ostream& s, float v)
    {
      return s << std::setfill(' ') << std::setw(7) << std::setprecision(5) << std::setiosflags(std::ios::showpos) << std::fixed << v;
    }
    
    inline std::ostream& write(std::ostream& s, int32_t v)
    {
      return s << std::setfill(' ') << std::setw(sizeof(v) * 3) << std::dec << v;
    }
    
    inline std::ostream& write(std::ostream& s, const char* v)
    {
      return s << v;
    }
    
    template<typename T>
    inline std::ostream& write(std::ostream& s, T x, T y)
    {
      ios_state_saver state(s);
      return write(write(write(write(write(s, "["), x), ", "), y), "]");
    }
    
    template<typename T>
    inline std::ostream& write(std::ostream& s, T x, T y, T z)
    {
      ios_state_saver state(s);
      return write(write(write(write(write(write(write(s, "["), x), ", "), y), ", "), z), "]");
    }
    
    template<typename T>
    inline std::ostream& write(std::ostream& s, T x, T y, T z, T w)
    {
      ios_state_saver state(s);
      return write(write(write(write(write(write(write(write(write(s, "["), x), ", "), y), ", "), z), ", "), w), "]");
    }
}

inline std::ostream& operator<<(std::ostream& s, const cl_int2& v)
{
  return detail::write(s, v.s[0], v.s[1]);
}

inline std::ostream& operator<<(std::ostream& s, const cl_int4& v)
{
  return detail::write(s, v.s[0], v.s[1], v.s[2], v.s[3]);
}

inline std::ostream& operator<<(std::ostream& s, const cl_float2& v)
{
  return detail::write(s, v.s[0], v.s[1]);
}

inline std::ostream& operator<<(std::ostream& s, const cl_float4& v)
{
  return detail::write(s, v.s[0], v.s[1], v.s[2], v.s[3]);
}

inline std::ostream& operator<<(std::ostream& s, const float3x3& v)
{
  return s << "[" << v.m0 << ", " << v.m1 << ", " << v.m2 << "]";
}

inline std::ostream& operator<<(std::ostream& s, const float4x4& v)
{
  return s << "[" << v.m0 << ", " << v.m1 << ", " << v.m2 << ", " << v.m3 << "]";
}

#endif
