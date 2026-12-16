#include "clMath.hpp"
#include "helpers.hpp"

#define RAYCASTER_DIR_MIN_VALUE       0.000001f
#define RAYCASTER_STEP                1.0f   // ray marching step in voxels

// 1/v without producing infinities for (almost) axis parallel rays
inline float safeInverse(float v)
{
    if (fabs(v) < RAYCASTER_DIR_MIN_VALUE) v = (v < 0.f) ? -RAYCASTER_DIR_MIN_VALUE : RAYCASTER_DIR_MIN_VALUE;
    return 1.0f / v;
}

// Slab test of a ray against the axis aligned box [boxMin, boxMax]^3.
// tNear is clamped to 0 so rays starting inside the box start at their origin.
inline bool intersectBox(float3 origin, float3 dir, float boxMin, float boxMax, float* tNear, float* tFar)
{
    float3 invDir = (float3){safeInverse(dir.x), safeInverse(dir.y), safeInverse(dir.z)};
    float3 t0 = ((float3)(boxMin) - origin) * invDir;
    float3 t1 = ((float3)(boxMax) - origin) * invDir;
    float3 tMin = fmin(t0, t1);
    float3 tMax = fmax(t0, t1);
    *tNear = fmax(fmax(tMin.x, tMin.y), fmax(tMin.z, 0.f));
    *tFar = fmin(fmin(tMax.x, tMax.y), tMax.z);
    return *tNear <= *tFar;
}

__kernel void raycastVolume_kernel(__global float* d_vertexMap, __global float* d_normalMap, __global float* d_depthMap, __global float* d_colorMap, __global const float* d_colorsTSDF, __global const float* d_valuesTSDF, float3x3 k, float3x3 kInv, float4x4 trans, float4x4 transInv, uint w, uint h, uint volumeRes, float volumeSize)
{
    // calculate thread indices
    uint idxX = get_global_id(0);
    uint idxY = get_global_id(1);

    // return if thread is out of bounds
    if (idxX >= w || idxY >= h) return;

    // calculate output 3D indices
    uint x = idxX + w * idxY;
    uint y = x + w * h;
    uint z = y + w * h;

    // initialize vertexmap, depthmap and normalmap with NaN
    d_vertexMap[x] = NAN;
    d_vertexMap[y] = NAN;
    d_vertexMap[z] = NAN;
    d_normalMap[x] = NAN;
    d_normalMap[y] = NAN;
    d_normalMap[z] = NAN;
    d_depthMap[x] = NAN;
    // initialize colormap with 0.f
    d_colorMap[x] = 0.f;
    d_colorMap[y] = 0.f;
    d_colorMap[z] = 0.f;

    //Backproject, transform to global space and transform to voxel space (Input: (x,y,z) with x in [0..imgWidth], y in [0..imgHeight], z in [depth in meters]
    float3 rayStart = convertGlobalVoxel(transformVector(trans, mulMV3(kInv, (float3){0.f, 0.f, 0.f})), volumeRes, volumeSize);
    float3 rayNext = convertGlobalVoxel(transformVector(trans, mulMV3(kInv, (float3){(float)(idxX), (float)(idxY), 1.f})), volumeRes, volumeSize);
    float3 rayDir = normalize(rayNext - rayStart);

    // Only march through the part of the ray inside the volume. safeLoadTSDF is defined for
    // positions in (0, volumeRes - 1), so the box is shrunk by one voxel on each side.
    // This also bounds the number of iterations for every ray direction.
    float tNear, tFar;
    if (!intersectBox(rayStart, rayDir, 1.0f, (float)volumeRes - 2.0f, &tNear, &tFar)) return;
    int nSteps = (int)((tFar - tNear) / RAYCASTER_STEP);

    float tPrev = tNear;
    float tsdfPrev = safeLoadTSDF(d_valuesTSDF, rayStart + tNear * rayDir, volumeRes, true);

    for (int i = 1; i <= nSteps; ++i) {
        float t = tNear + i * RAYCASTER_STEP;
        float tsdfCurr = safeLoadTSDF(d_valuesTSDF, rayStart + t * rayDir, volumeRes, true);
        if (tsdfPrev < 0 && tsdfCurr > 0) { //Zero crossing found
            // Linear interpolation of the zero crossing between the two samples
            float tHit = tPrev + (t - tPrev) * tsdfPrev / (tsdfPrev - tsdfCurr);
            float3 currPos = rayStart + tHit * rayDir;

            //calculate vertex map
            float3 vertex = transformVector(transInv, convertVoxelGlobal(currPos, volumeRes, volumeSize));
            d_vertexMap[x] = vertex.x;
            d_vertexMap[y] = vertex.y;
            d_vertexMap[z] = vertex.z;

            //calculate depth
            //inverse of: vertex = (kInv * make_float3(x, y, 1.0f)) * depth;
            d_depthMap[x] = length(vertex) / length(mulMV3(kInv, (float3){idxX, idxY, 1.0f}));

            //Colors
            float3 color = safeLoadColor(d_colorsTSDF, d_valuesTSDF, currPos, volumeRes, volumeSize);
            d_colorMap[x] = color.x;
            d_colorMap[y] = color.y;
            d_colorMap[z] = color.z;

            //compute normal from central differences. Unlike the surface search it requires fully
            //observed neighbourhoods, otherwise the normal is left undefined (NaN)
            float3 posForward, normal, f1, f2;
            posForward = currPos;
            posForward.x -= 1.f;
            f1.x = safeLoadTSDF(d_valuesTSDF, posForward, volumeRes, false);
            posForward = currPos;
            posForward.y -= 1.f;
            f1.y = safeLoadTSDF(d_valuesTSDF, posForward, volumeRes, false);
            posForward = currPos;
            posForward.z -= 1.f;
            f1.z = safeLoadTSDF(d_valuesTSDF, posForward, volumeRes, false);
            posForward = currPos;
            posForward.x += 1.f;
            f2.x = safeLoadTSDF(d_valuesTSDF, posForward, volumeRes, false);
            posForward = currPos;
            posForward.y += 1.f;
            f2.y = safeLoadTSDF(d_valuesTSDF, posForward, volumeRes, false);
            posForward = currPos;
            posForward.z += 1.f;
            f2.z = safeLoadTSDF(d_valuesTSDF, posForward, volumeRes, false);
            if(isnan(f1.x) || isnan(f1.y) || isnan(f1.z) || isnan(f2.x) || isnan(f2.y) || isnan(f2.z)) return;
            normal = f2 - f1;
            normal = normalize(normal);

            //write normal to buffer
            float3 transformedNormal = transformNormal(transInv, normal);
            d_normalMap[x] = transformedNormal.x;
            d_normalMap[y] = transformedNormal.y;
            d_normalMap[z] = transformedNormal.z;
            break;
        }
        tsdfPrev = tsdfCurr;
        tPrev = t;
    }
}
