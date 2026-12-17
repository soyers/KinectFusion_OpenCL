// Device functions shared by the programs of the reconstruction. Every program is built with this
// file in front of its own sources (see the buildProgram functions of the components).
//
// World coordinates are metres in the frame of the volume, a cube of side volumeSize centred at the
// origin. Voxel coordinates are measured in voxel sizes from its corner, and voxel (x, y, z) holds
// the TSDF at the integer voxel coordinates (x, y, z).

// The device functions are inline: PoCL ran the raycast about 5 % slower without.

// Maps of float3 values (vertices, normals, colors) are planar: the x components of all n elements,
// then the y components, then the z components.
inline float3 load3(__global const float* restrict map, const uint i, const uint n)
{
    return (float3)(map[i], map[i + n], map[i + 2 * n]);
}

inline void store3(__global float* restrict map, const uint i, const uint n, const float3 value)
{
    map[i] = value.x;
    map[i + n] = value.y;
    map[i + 2 * n] = value.z;
}

// A 4x4 matrix as kernel argument, row by row: the host passes a cl_float16 (see
// gpu/kernel_arguments.hpp). A 3x3 matrix M is passed as the 4x4 matrix [[M, 0], [0, 1]], of which
// only the upper left block is read. Matrices are not passed to functions as float16, a vector of 16
// floats changes the calling convention on CPUs without AVX-512, which compilers warn about.
typedef struct
{
    float4 row0;
    float4 row1;
    float4 row2;
    float4 row3;
} Matrix4;

// The upper left 3x3 block of m times vec
inline float3 mulMV3(const Matrix4 m, const float3 vec)
{
    return (float3)(dot(m.row0.xyz, vec), dot(m.row1.xyz, vec), dot(m.row2.xyz, vec));
}

inline float4 mulMV4(const Matrix4 m, const float4 vec)
{
    return (float4)(dot(m.row0, vec), dot(m.row1, vec), dot(m.row2, vec), dot(m.row3, vec));
}

// Rigid transformation of a point
inline float3 transformVector(const Matrix4 m, const float3 v)
{
    const float4 r = mulMV4(m, (float4)(v.x, v.y, v.z, 1.f));
    return (float3)(r.x, r.y, r.z);
}

// Direction v rotated by the rotation of a rigid transformation, normalized
inline float3 transformNormal(const Matrix4 m, const float3 v)
{
    return normalize(mulMV3(m, normalize(v)));
}

// Pixel coordinates of a point in camera coordinates, k is the camera matrix
inline float2 projectPoint(const float3 vert, const Matrix4 k)
{
    const float3 tmp = mulMV3(k, vert);
    return (float2)(tmp.x / tmp.z, tmp.y / tmp.z);
}

// Measured depths up to and including depthTrunc are valid, NaN and depths of 1 cm or less are not
inline bool isValidDepth(const float v, const float depthTrunc)
{
    return !(isnan(v) || v <= 0.01f || v > depthTrunc);
}

// World coordinates of a point in voxel coordinates
inline float3 convertVoxelGlobal(const float3 point, const uint volumeRes, const float volumeSize)
{
    const float voxelSize = volumeSize / volumeRes;
    return (point * voxelSize) - volumeSize / 2;
}

// Voxel coordinates of a point in world coordinates
inline float3 convertGlobalVoxel(const float3 point, const uint volumeRes, const float volumeSize)
{
    const float voxelSize = volumeSize / volumeRes;
    return (point + volumeSize / 2) / voxelSize;
}
