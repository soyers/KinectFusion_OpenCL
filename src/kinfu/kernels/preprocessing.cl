/* Preprocessing of depth images for tracking: bilateral filter, depth pyramid, vertex and normal
 * maps, and the pyramid of the model's vertex and normal maps.
 *
 * Images are row-major. Vertex and normal maps are planar (see load3). Invalid depths, vertices
 * and normals are NaN, and every validity test is written so that NaN fails it. Normals point
 * away from the camera.
 *
 * Both pyramids sample centres: pixel (x, y) of a level is centred on pixel (2x, 2y) of the
 * next finer level, so the intrinsics of a level are exactly half of the finer ones.
 *
 * Built by Preprocessing::buildProgram with common.cl prepended and -DBILATERAL_RADIUS=..
 * -DIMAGE_WG_WIDTH=.. -DIMAGE_WG_HEIGHT=.., the radius of the bilateral filter and the work-group
 * size of all image kernels.
 */

/* Binomial weights 1 4 6 4 1; their outer product is the 5x5 kernel of both pyramids. The
 * weights are renormalized over the samples used, so their normalization 1/16 is left out. */
__constant float kBinomial[5] = {1.f, 4.f, 6.f, 4.f, 1.f};

/* The depths a work-group of bilateral_filter reads: its IMAGE_WG_WIDTH x IMAGE_WG_HEIGHT pixels
 * and an apron of BILATERAL_RADIUS pixels around them. */
#define BILATERAL_TILE_WIDTH (IMAGE_WG_WIDTH + 2 * BILATERAL_RADIUS)
#define BILATERAL_TILE_HEIGHT (IMAGE_WG_HEIGHT + 2 * BILATERAL_RADIUS)

/* Edge-preserving smoothing: a valid pixel becomes the mean of the valid pixels of its
 * (2 BILATERAL_RADIUS + 1)^2 window, weighted by exp(-|offset|^2 spatialFactor - (d - d_centre)^2
 * rangeFactor) with spatialFactor = 1 / (2 sigma_s^2) and rangeFactor = 1 / (2 sigma_r^2).
 * Invalid pixels stay invalid and do not contribute.
 *
 * The work-group first copies its tile into local memory, with NaN outside the image: each depth
 * is then read from global memory once per work-group instead of once per window containing it,
 * and the window loops have constant bounds, the taps outside the image being skipped as
 * invalid. The weights use the full-precision exp: native_exp would make the filter several
 * times faster on an AMD iGPU, but its accuracy is implementation-defined. */
__kernel __attribute__((reqd_work_group_size(IMAGE_WG_WIDTH, IMAGE_WG_HEIGHT, 1))) void bilateral_filter(
    __global const float* restrict depth, __global float* restrict filtered, const uint width, const uint height,
    const float spatialFactor, const float rangeFactor)
{
    __local float tile[BILATERAL_TILE_HEIGHT][BILATERAL_TILE_WIDTH];
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    /* Signed: the apron of the tile begins left of and above the image */
    const int tileLeft = (int)get_group_id(0) * IMAGE_WG_WIDTH - BILATERAL_RADIUS;
    const int tileTop = (int)get_group_id(1) * IMAGE_WG_HEIGHT - BILATERAL_RADIUS;
    for (int ty = ly; ty < BILATERAL_TILE_HEIGHT; ty += IMAGE_WG_HEIGHT) {
        for (int tx = lx; tx < BILATERAL_TILE_WIDTH; tx += IMAGE_WG_WIDTH) {
            const int u = tileLeft + tx;
            const int v = tileTop + ty;
            tile[ty][tx] = (u >= 0 && u < (int)width && v >= 0 && v < (int)height) ? depth[(uint)v * width + (uint)u]
                                                                                   : NAN;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x < width && y < height) {
        const float centre = tile[ly + BILATERAL_RADIUS][lx + BILATERAL_RADIUS];
        float result = NAN;
        if (!isnan(centre)) {
            float sum = 0.f;
            float weightSum = 0.f;
            for (int dv = -BILATERAL_RADIUS; dv <= BILATERAL_RADIUS; ++dv) {
                for (int du = -BILATERAL_RADIUS; du <= BILATERAL_RADIUS; ++du) {
                    const float d = tile[ly + BILATERAL_RADIUS + dv][lx + BILATERAL_RADIUS + du];
                    if (isnan(d))
                        continue;
                    const float weight =
                        exp(-(float)(du * du + dv * dv) * spatialFactor - (d - centre) * (d - centre) * rangeFactor);
                    sum += weight * d;
                    weightSum += weight;
                }
            }
            result = sum / weightSum;
        }
        filtered[y * width + x] = result;
    }
}

/* Next coarser depth level: the binomially weighted mean of the 5x5 finer samples around the
 * centre whose depth is within band of the centre depth, so that depth edges are not blurred.
 * An invalid centre passes no sample and stays invalid. */
__kernel void depth_pyramid_down(__global const float* restrict fine, __global float* restrict coarse,
                                 const uint fineWidth, const uint fineHeight, const uint width, const uint height,
                                 const float band)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= width || y >= height)
        return;
    const float centre = fine[2 * y * fineWidth + 2 * x];
    float sum = 0.f;
    float weightSum = 0.f;
    for (int dv = -2; dv <= 2; ++dv) {
        const int v = 2 * (int)y + dv; /* signed: the window reaches above the image */
        if (v < 0 || v >= (int)fineHeight)
            continue;
        for (int du = -2; du <= 2; ++du) {
            const int u = 2 * (int)x + du;
            if (u < 0 || u >= (int)fineWidth)
                continue;
            const float d = fine[(uint)v * fineWidth + (uint)u];
            if (fabs(d - centre) <= band) {
                const float weight = kBinomial[du + 2] * kBinomial[dv + 2];
                sum += weight * d;
                weightSum += weight;
            }
        }
    }
    coarse[y * width + x] = weightSum > 0.f ? sum / weightSum : NAN;
}

/* Camera-frame point of pixel (u, v) at depth z; intrinsics = (fx, fy, cx, cy). */
float3 backproject(const uint u, const uint v, const float z, const float4 intrinsics)
{
    return (float3)(((float)u - intrinsics.z) / intrinsics.x * z, ((float)v - intrinsics.w) / intrinsics.y * z, z);
}

/* Vertex and normal map of one pyramid level. The normal is the normalized cross product of
 * the central differences of the four neighbours, (right - left) x (down - up), which points
 * away from the camera. It is invalid at the image border, next to invalid pixels and across
 * depth discontinuities, where a normal would describe no surface: a one-pixel depth difference
 * must not exceed the step of a surface whose normal is inclined by up to 80 degrees to the
 * viewing ray, about z tan(80 deg) / f, plus three disparity quantization steps of the sensor,
 * z^2 / (8 fb) = 2.85e-3 z^2 each (1/8 px disparity, fb = 43.5 px m):
 *     |dz| <= z tan(80 deg) / f + 3 * 2.85e-3 z^2,
 * with f = fx of this level for horizontal and fy for vertical neighbours. Hence
 * maxSlope = tan(80 deg) / (fx, fy) and noiseFactor = 3 * 2.85e-3 / m. */
__kernel void vertex_normal_map(__global const float* restrict depth, __global float* restrict vertices,
                                __global float* restrict normals, const uint width, const uint height,
                                const float4 intrinsics, const float2 maxSlope, const float noiseFactor)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= width || y >= height)
        return;
    const uint i = y * width + x;
    const uint pixels = width * height;
    const float z = depth[i];
    store3(vertices, i, pixels, backproject(x, y, z, intrinsics));

    float3 normal = (float3)(NAN);
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        const float left = depth[i - 1];
        const float right = depth[i + 1];
        const float up = depth[i - width];
        const float down = depth[i + width];
        const float noise = noiseFactor * z * z;
        const float maxStepX = z * maxSlope.x + noise;
        const float maxStepY = z * maxSlope.y + noise;
        if (fabs(right - z) <= maxStepX && fabs(z - left) <= maxStepX && fabs(down - z) <= maxStepY &&
            fabs(z - up) <= maxStepY) {
            const float3 dx = backproject(x + 1, y, right, intrinsics) - backproject(x - 1, y, left, intrinsics);
            const float3 dy = backproject(x, y + 1, down, intrinsics) - backproject(x, y - 1, up, intrinsics);
            normal = normalize(cross(dx, dy));
        }
    }
    store3(normals, i, pixels, normal);
}

/* Next coarser level of the model's vertex and normal maps with the sampling of
 * depth_pyramid_down: binomial 5x5 weights over the samples with a valid normal whose depth
 * (vertex z) is within band of the centre's; vertices are averaged, normals averaged and
 * renormalized. A centre without valid vertex and normal stays invalid. The third dimension of the
 * launch are the images, whose maps follow one another. */
__kernel void model_pyramid_down(__global const float* restrict fineVertices,
                                 __global const float* restrict fineNormals, __global float* restrict vertices,
                                 __global float* restrict normals,
                                 const uint fineWidth, const uint fineHeight, const uint width, const uint height,
                                 const float band)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= width || y >= height)
        return;
    const uint finePixels = fineWidth * fineHeight;
    const uint pixels = width * height;
    const uint image = (uint)get_group_id(2); /* the work-groups have one item in this dimension */
    fineVertices += 3 * finePixels * image;
    fineNormals += 3 * finePixels * image;
    vertices += 3 * pixels * image;
    normals += 3 * pixels * image;
    const uint centre = 2 * y * fineWidth + 2 * x;
    const float centreDepth = isnan(fineNormals[centre]) ? NAN : fineVertices[centre + 2 * finePixels];
    float3 vertexSum = (float3)(0.f);
    float3 normalSum = (float3)(0.f);
    float weightSum = 0.f;
    for (int dv = -2; dv <= 2; ++dv) {
        const int v = 2 * (int)y + dv; /* signed: the window reaches above the image */
        if (v < 0 || v >= (int)fineHeight)
            continue;
        for (int du = -2; du <= 2; ++du) {
            const int u = 2 * (int)x + du;
            if (u < 0 || u >= (int)fineWidth)
                continue;
            const uint j = (uint)v * fineWidth + (uint)u;
            const float3 vertex = load3(fineVertices, j, finePixels);
            const float3 normal = load3(fineNormals, j, finePixels);
            if (fabs(vertex.z - centreDepth) <= band && !isnan(normal.x)) {
                const float weight = kBinomial[du + 2] * kBinomial[dv + 2];
                vertexSum += weight * vertex;
                normalSum += weight * normal;
                weightSum += weight;
            }
        }
    }
    const uint i = y * width + x;
    const bool valid = weightSum > 0.f;
    store3(vertices, i, pixels, valid ? vertexSum / weightSum : (float3)(NAN));
    store3(normals, i, pixels, valid ? normalize(normalSum) : (float3)(NAN));
}
