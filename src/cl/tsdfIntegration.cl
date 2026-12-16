#include "clMath.hpp"
#include "helpers.hpp"

__kernel void tsdfIntegration_kernel(__global float* d_values, __global float* d_weights, __global float* d_colors, __global const float* d_depthMap, __global const float* d_colorImage, float3x3 k, float4x4 transInv, float maxTrunc, float minTrunc, float maxWeight, uint w, uint h, uint volumeRes, float volumeSize)
{
    // calculate thread indices
    uint idxX = get_global_id(0);
    uint idxY = get_global_id(1);
    uint idxZ = get_global_id(2);

    // return if thread is out of bounds
    if (idxX >= volumeRes || idxY >= volumeRes || idxZ >= volumeRes) return;

    // calculate the index of the current voxel
    uint ind = idxX + volumeRes * (idxY + volumeRes * idxZ);

    // compute global coordinates
    float3 vGlobalCoord = convertVoxelGlobal((float3){idxX, idxY, idxZ}, volumeRes, volumeSize);
    float3 vertex = transformVector(transInv, vGlobalCoord);

    // voxels behind or too close to the camera can not be observed
    if (vertex.z < 0.01f) return;

    // perspective project vertex coordinates
    float2 vProjected = projectPoint(vertex, k);

    // interpolate depth value with nearest neighbour
    int2 p = (int2){(int)floor(vProjected.x + 0.5f), (int)floor(vProjected.y + 0.5f)};

    // Stop if projected point is outside of camera frustum
    if (p.x < 0 || p.y < 0 || p.x >= (int)w || p.y >= (int)h) return;

    float depth = d_depthMap[p.x + p.y * w];
    if (isnan(depth) || depth <= 0.f) return;

    //Calculate sdf and weight
    float sdf = vertex.z - depth;

    //truncate sdf
    if (sdf <= maxTrunc) {
        float tsdfNew;
        float weightNew;
        if (sdf > 0) {
            weightNew = 1.0f - sdf / maxTrunc;
            tsdfNew = min(1.0f, sdf / maxTrunc);
        } else {
            weightNew = 1.0f;
            tsdfNew = max(-1.0f, sdf / minTrunc);
        }

        // A zero weight carries no information. Integrating it into a voxel that was never
        // observed would compute 0/0 and poison the voxel with NaN forever.
        if (!(weightNew > 0.f)) return;

        float weightOld = d_weights[ind];
        float weightSum = weightOld + weightNew;

        //compute updated TSDF value, unobserved voxels (weight 0) store NaN
        float valueOld = weightOld > 0.f ? d_values[ind] : 0.f;
        d_values[ind] = (valueOld * weightOld + tsdfNew * weightNew) / weightSum;

        //updade colors
        uint volumeNPixels = volumeRes * volumeRes * volumeRes;
        float3 oldColor = (float3){d_colors[ind], d_colors[ind + volumeNPixels], d_colors[ind + volumeNPixels * 2]};
        float3 color = (float3){d_colorImage[p.x + p.y * w], d_colorImage[p.x + p.y * w + w*h], d_colorImage[p.x + p.y * w + w*h*2]};
        color = (oldColor * weightOld + color * weightNew) / weightSum;
        d_colors[ind] = color.x;
        d_colors[ind + volumeNPixels] = color.y;
        d_colors[ind + volumeNPixels * 2] = color.z;

        //store the new weight, limited to maxWeight so the model can still adapt to changes
        d_weights[ind] = min(weightSum, maxWeight);
    }
}
