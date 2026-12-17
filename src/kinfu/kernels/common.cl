// Device functions shared by the programs of the reconstruction. Every program is built with this
// file in front of its own source (see opencl_frame.cpp).
//
// World coordinates are metres in the frame of the volume, a cube of side volumeSize centred at the
// origin. Voxel coordinates are measured in voxel sizes from its corner, and voxel (x, y, z) holds
// the TSDF at the integer voxel coordinates (x, y, z).

// Matrices as kernel arguments, row by row. The host passes them as the structs of
// kinfu/kernel_matrices.hpp, whose rows have the size and alignment of float3 and float4.
typedef struct
{
   float3 m0; //Row 1
   float3 m1; //Row 2
   float3 m2; //Row 3
} float3x3;

typedef struct
{
   float4 m0; //Row 1
   float4 m1; //Row 2
   float4 m2; //Row 3
   float4 m3; //Row 4
} float4x4;

float4 mulMV4(const float4x4 mat, const float4 vec)
{
    return (float4){dot(mat.m0, vec), dot(mat.m1, vec), dot(mat.m2, vec), dot(mat.m3, vec)};
}

float3 mulMV3(const float3x3 mat, const float3 vec)
{
    return (float3){dot(mat.m0, vec), dot(mat.m1, vec), dot(mat.m2, vec)};
}

// Rigid transformation of a point
float3 transformVector(const float4x4 m, const float3 v)
{
  float4 r = (float4){v.x, v.y, v.z, 1};
  r = mulMV4(m,r);
  return (float3){r.x, r.y, r.z};
}

// Direction v rotated by the rotation of a rigid transformation, normalized
float3 transformNormal(const float4x4 m, const float3 v)
{
  float3x3 t;
  t.m0 = (float3){m.m0.x, m.m0.y, m.m0.z};
  t.m1 = (float3){m.m1.x, m.m1.y, m.m1.z};
  t.m2 = (float3){m.m2.x, m.m2.y, m.m2.z};
  return normalize(mulMV3(t, normalize(v)));
}

// Pixel coordinates of a point in camera coordinates, k is the camera matrix
inline float2 projectPoint(float3 vert, float3x3 k)
{
    float3 tmp = mulMV3(k, vert);
    return (float2){tmp.x / tmp.z, tmp.y / tmp.z};
}

// Measured depths up to and including depthTrunc are valid, NaN and depths of 1 cm or less are not
inline bool isValidDepth(float v, float depthTrunc)
{
    return !(isnan(v) || v <= 0.01f || v > depthTrunc);
}

inline float3 convertVoxelGlobal(float3 point, uint volumeRes, float volumeSize)
{
    // Calculate size of one voxel
    float voxelSize = volumeSize / volumeRes;
    return (point * voxelSize) - volumeSize / 2;
}

inline float3 convertGlobalVoxel(float3 point, uint volumeRes, float volumeSize)
{
    // Calculate size of one voxel
    float voxelSize = volumeSize / volumeRes;
    return (point + volumeSize / 2) / voxelSize;
}
