// TSDF integration of a depth image with its colors (planar RGB), one work-item per voxel: the
// truncated signed distance and the color of voxel (x, y, z) become weighted means over the frames.
// The sample is the depth of the pixel onto which the voxel projects (nearest neighbour). Distances
// behind the surface beyond maxTrunc are not fused, distances in front of it are truncated to -1 at
// minTrunc. A sample's weight falls from 1 at the surface to 0 at maxTrunc behind it. k is the camera
// matrix, transInv the pose T_camera_volume.
//
// The kernel does all of its work in its body: PoCL runs it about 60 % slower if the work is moved
// into a function of its own.
__kernel void tsdf_integration(__global float* restrict values, __global float* restrict weights,
                               __global float* restrict colors, __global const float* restrict depthMap,
                               __global const float* restrict colorImage, const Matrix4 k, const Matrix4 transInv,
                               const float maxTrunc, const float minTrunc, const float maxWeight, const uint w,
                               const uint h, const uint volumeRes, const float volumeSize)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    const uint z = (uint)get_global_id(2);
    if (x >= volumeRes || y >= volumeRes || z >= volumeRes)
        return;

    const uint ind = x + volumeRes * (y + volumeRes * z);
    const float3 vGlobalCoord = convertVoxelGlobal((float3)((float)x, (float)y, (float)z), volumeRes, volumeSize);
    const float3 vertex = transformVector(transInv, vGlobalCoord);

    // Every test below also rejects NaN, which a pose that is not finite produces.

    // Voxels behind the camera or less than 1 cm in front of it are not fused, whatever the depth range
    // of the measurements: the projection divides by their depth
    if (!(vertex.z >= 0.01f))
        return;

    // Outside of the camera frustum: the nearest pixel is not in the image. Tested before the
    // conversion to int, which is undefined for values out of its range.
    const float2 vProjected = projectPoint(vertex, k);
    if (!(vProjected.x >= -0.5f && vProjected.x < (float)w - 0.5f && vProjected.y >= -0.5f &&
          vProjected.y < (float)h - 0.5f))
        return;
    const int2 p = (int2)((int)floor(vProjected.x + 0.5f), (int)floor(vProjected.y + 0.5f));

    const uint pixel = (uint)p.x + (uint)p.y * w;
    const float depth = depthMap[pixel];
    if (!(depth > 0.f))
        return;

    // Not fused farther than maxTrunc behind the surface
    const float sdf = vertex.z - depth;
    if (!(sdf <= maxTrunc))
        return;

    float tsdfNew;
    float weightNew;
    if (sdf > 0) {
        weightNew = 1.0f - sdf / maxTrunc;
        tsdfNew = min(1.0f, sdf / maxTrunc);
    } else {
        weightNew = 1.0f;
        tsdfNew = max(-1.0f, sdf / minTrunc);
    }

    // A zero weight carries no information. Integrating it into a voxel that was never observed
    // would compute 0/0 and poison the voxel with NaN forever.
    if (!(weightNew > 0.f))
        return;

    const float weightOld = weights[ind];
    const float weightSum = weightOld + weightNew;

    // Unobserved voxels (weight 0) store NaN
    const float valueOld = weightOld > 0.f ? values[ind] : 0.f;
    values[ind] = (valueOld * weightOld + tsdfNew * weightNew) / weightSum;

    const uint voxelCount = volumeRes * volumeRes * volumeRes;
    const float3 oldColor = load3(colors, ind, voxelCount);
    float3 color = load3(colorImage, pixel, w * h);
    color = (oldColor * weightOld + color * weightNew) / weightSum;
    store3(colors, ind, voxelCount, color);

    // Limited to maxWeight, so that the model can still adapt to changes
    weights[ind] = min(weightSum, maxWeight);
}
