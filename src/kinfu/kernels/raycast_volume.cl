#define RAYCASTER_DIR_MIN_VALUE 0.000001f
#define RAYCASTER_STEP 1.0f // ray marching step in voxels

inline uint voxelIndex(const uint3 pos, const uint volumeRes)
{
    return pos.x + volumeRes * (pos.y + volumeRes * pos.z);
}

// Trilinear interpolation of the TSDF. Unobserved voxels are NaN.
// skipUnobserved = true: unobserved corners are ignored and the weights of the observed corners
//   are renormalized, so unobserved voxels neither invalidate nor bias the result. NaN is only
//   returned if no corner was observed.
// skipUnobserved = false: NaN is returned as soon as a corner with nonzero weight is unobserved.
// Requires point + 1 < volumeRes on every axis.
inline float trilinearTSDFValues(__global const float* restrict values, const float3 point, const uint volumeRes,
                                 const bool skipUnobserved)
{
    const uint3 floored = (uint3)((uint)point.x, (uint)point.y, (uint)point.z);
    const float3 posInside = point - (float3)((float)floored.x, (float)floored.y, (float)floored.z);

    float sum = 0.f;
    float weightSum = 0.f;
    for (uint dz = 0; dz < 2; ++dz) {
        for (uint dy = 0; dy < 2; ++dy) {
            for (uint dx = 0; dx < 2; ++dx) {
                const float weight = (dx ? posInside.x : 1.f - posInside.x) * (dy ? posInside.y : 1.f - posInside.y) *
                                     (dz ? posInside.z : 1.f - posInside.z);
                if (!(weight > 0.f))
                    continue;
                const float value = values[voxelIndex(floored + (uint3)(dx, dy, dz), volumeRes)];
                if (isnan(value)) {
                    if (!skipUnobserved)
                        return NAN;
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
inline float3 trilinearTSDFColors(__global const float* restrict colors, __global const float* restrict values,
                                  const float3 point, const uint volumeRes)
{
    const uint3 floored = (uint3)((uint)point.x, (uint)point.y, (uint)point.z);
    const float3 posInside = point - (float3)((float)floored.x, (float)floored.y, (float)floored.z);

    float3 sum = (float3)(0.f, 0.f, 0.f);
    float weightSum = 0.f;
    for (uint dz = 0; dz < 2; ++dz) {
        for (uint dy = 0; dy < 2; ++dy) {
            for (uint dx = 0; dx < 2; ++dx) {
                const float weight = (dx ? posInside.x : 1.f - posInside.x) * (dy ? posInside.y : 1.f - posInside.y) *
                                     (dz ? posInside.z : 1.f - posInside.z);
                if (!(weight > 0.f))
                    continue;
                const uint corner = voxelIndex(floored + (uint3)(dx, dy, dz), volumeRes);
                if (isnan(values[corner]))
                    continue;
                sum += weight * load3(colors, corner, volumeRes * volumeRes * volumeRes);
                weightSum += weight;
            }
        }
    }
    return weightSum > 0.f ? sum / weightSum : (float3)(0.f, 0.f, 0.f);
}

// Whether the trilinear interpolations are defined at pos: inside the volume, off its border
// voxels. False for NaN, which would index the volume out of its bounds.
inline bool isInterpolable(const float3 pos, const uint volumeRes)
{
    return pos.x > 0 && pos.x + 1 < volumeRes && pos.y > 0 && pos.y + 1 < volumeRes && pos.z > 0 &&
           pos.z + 1 < volumeRes;
}

// The color at pos, black outside of the volume
inline float3 safeLoadColor(__global const float* restrict colors, __global const float* restrict values,
                            const float3 pos, const uint volumeRes)
{
    if (!isInterpolable(pos, volumeRes))
        return (float3)(0.f, 0.f, 0.f);
    return trilinearTSDFColors(colors, values, pos, volumeRes);
}

// The TSDF at pos, NaN outside of the volume
inline float safeLoadTSDF(__global const float* restrict values, const float3 pos, const uint volumeRes,
                          const bool skipUnobserved)
{
    if (!isInterpolable(pos, volumeRes))
        return NAN;
    return trilinearTSDFValues(values, pos, volumeRes, skipUnobserved);
}

// Gradient of the TSDF at pos from central differences over one voxel, NaN unless all six samples
// are defined without unobserved voxels: unlike the surface search, the normals require completely
// observed neighbourhoods.
inline float3 tsdfGradient(__global const float* restrict values, const float3 pos, const uint volumeRes)
{
    const float3 lower = (float3)(safeLoadTSDF(values, pos - (float3)(1.f, 0.f, 0.f), volumeRes, false),
                                  safeLoadTSDF(values, pos - (float3)(0.f, 1.f, 0.f), volumeRes, false),
                                  safeLoadTSDF(values, pos - (float3)(0.f, 0.f, 1.f), volumeRes, false));
    const float3 upper = (float3)(safeLoadTSDF(values, pos + (float3)(1.f, 0.f, 0.f), volumeRes, false),
                                  safeLoadTSDF(values, pos + (float3)(0.f, 1.f, 0.f), volumeRes, false),
                                  safeLoadTSDF(values, pos + (float3)(0.f, 0.f, 1.f), volumeRes, false));
    if (any(isnan(lower)) || any(isnan(upper)))
        return (float3)(NAN, NAN, NAN);
    return upper - lower;
}

// 1/v without producing infinities for (almost) axis parallel rays
inline float safeInverse(float v)
{
    if (fabs(v) < RAYCASTER_DIR_MIN_VALUE)
        v = (v < 0.f) ? -RAYCASTER_DIR_MIN_VALUE : RAYCASTER_DIR_MIN_VALUE;
    return 1.0f / v;
}

// Slab test of a ray against the axis aligned box [boxMin, boxMax]^3, false if the ray misses the
// box, its origin or direction is not finite or its direction is not of unit length. tFar - tNear
// is at most the diagonal of the box divided by the length of the direction. tNear is clamped to 0
// so rays starting inside the box start at their origin.
inline bool intersectBox(const float3 origin, const float3 dir, const float boxMin, const float boxMax,
                         float* restrict tNear, float* restrict tFar)
{
    // fmin and fmax ignore NaN, so only the slabs of its other components would bound a ray with a
    // NaN component, those of zero components at 1 / RAYCASTER_DIR_MIN_VALUE times the box: tens of
    // millions of steps, which hung a GPU. normalize() does not make every component NaN on every
    // device: rusticl kept the zero components of (0, 0, NaN). A direction of zero length, which
    // normalize() returns for the zero vector, has the same slabs.
    if (!all(isfinite(origin)) || !all(isfinite(dir)) || !(dot(dir, dir) > 0.25f))
        return false;
    const float3 invDir = (float3)(safeInverse(dir.x), safeInverse(dir.y), safeInverse(dir.z));
    const float3 t0 = (boxMin - origin) * invDir;
    const float3 t1 = (boxMax - origin) * invDir;
    const float3 tMin = fmin(t0, t1);
    const float3 tMax = fmax(t0, t1);
    *tNear = fmax(fmax(tMin.x, tMin.y), fmax(tMin.z, 0.f));
    *tFar = fmin(fmin(tMax.x, tMax.y), tMax.z);
    return *tNear <= *tFar;
}

// Predicts the surface seen by the camera at the pose trans = T_volume_camera (transInv its
// inverse, kInv the inverse camera matrix) by marching the ray through each pixel and finding
// the first zero crossing of the TSDF from in front of the surface to behind it. Writes the
// vertex, the normal (both in the camera frame), the depth and the color of the surface; pixels
// without one get NaN and black.
__kernel void raycast_volume(__global float* restrict vertices, __global float* restrict normals,
                             __global float* restrict depths, __global float* restrict colorMap,
                             __global const float* restrict colors, __global const float* restrict values,
                             const Matrix4 kInv, const Matrix4 trans, const Matrix4 transInv, const uint w,
                             const uint h, const uint volumeRes, const float volumeSize)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= w || y >= h)
        return;

    const uint pixel = x + w * y;
    const uint n = w * h;
    store3(vertices, pixel, n, (float3)(NAN, NAN, NAN));
    store3(normals, pixel, n, (float3)(NAN, NAN, NAN));
    depths[pixel] = NAN;
    store3(colorMap, pixel, n, (float3)(0.f, 0.f, 0.f));

    // The ray from the camera centre through the pixel, in voxel coordinates
    const float3 pixelRay = mulMV3(kInv, (float3)((float)x, (float)y, 1.f));
    const float3 rayStart =
        convertGlobalVoxel(transformVector(trans, mulMV3(kInv, (float3)(0.f, 0.f, 0.f))), volumeRes, volumeSize);
    const float3 rayNext = convertGlobalVoxel(transformVector(trans, pixelRay), volumeRes, volumeSize);
    const float3 rayDir = normalize(rayNext - rayStart);

    // Only march through the part of the ray inside the volume. safeLoadTSDF is defined for
    // positions in (0, volumeRes - 1), so the box is shrunk by one voxel on each side.
    float tNear;
    float tFar;
    if (!intersectBox(rayStart, rayDir, 1.0f, (float)volumeRes - 2.0f, &tNear, &tFar))
        return;
    // The diagonal of the volume bounds the steps through the box along a direction of unit length.
    // The bound does not depend on the ray, so no input can make the loop run longer, and it keeps
    // the conversion to int in range.
    const float maxSteps = ceil(1.7320508f * (float)volumeRes / RAYCASTER_STEP) + 1.f;
    const int nSteps = (int)fmin((tFar - tNear) / RAYCASTER_STEP, maxSteps);

    float tPrev = tNear;
    float tsdfPrev = safeLoadTSDF(values, rayStart + tNear * rayDir, volumeRes, true);
    for (int i = 1; i <= nSteps; ++i) {
        const float t = tNear + i * RAYCASTER_STEP;
        const float tsdfCurr = safeLoadTSDF(values, rayStart + t * rayDir, volumeRes, true);
        if (tsdfPrev < 0 && tsdfCurr > 0) {
            // Linear interpolation of the zero crossing between the two samples
            const float tHit = tPrev + (t - tPrev) * tsdfPrev / (tsdfPrev - tsdfCurr);
            const float3 currPos = rayStart + tHit * rayDir;

            const float3 vertex = transformVector(transInv, convertVoxelGlobal(currPos, volumeRes, volumeSize));
            store3(vertices, pixel, n, vertex);
            // vertex = depth K^-1 (x, y, 1)
            depths[pixel] = length(vertex) / length(pixelRay);
            store3(colorMap, pixel, n, safeLoadColor(colors, values, currPos, volumeRes));

            // The normal stays NaN unless the gradient is defined and not zero: normalize() would
            // return a normal of zero length for a TSDF that is flat around the hit
            const float3 gradient = tsdfGradient(values, currPos, volumeRes);
            if (dot(gradient, gradient) > 0.f)
                store3(normals, pixel, n, transformNormal(transInv, normalize(gradient)));
            return;
        }
        tsdfPrev = tsdfCurr;
        tPrev = t;
    }
}
