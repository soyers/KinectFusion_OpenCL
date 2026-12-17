// Test kernels that evaluate device functions of the reconstruction kernels for
// test_kernel_helpers.cpp, one input per work-item. Built with common.cl and normal_map.cl in front.
// Points, directions and pixels are stored as consecutive components (vload3, vstore2).

__kernel void is_valid_depth(__global const float* depths, const float depthTrunc, __global float* valid)
{
    const int i = (int)get_global_id(0);
    valid[i] = isValidDepth(depths[i], depthTrunc) ? 1.f : 0.f;
}

__kernel void truncate_derivative(__global const float* derivatives, const float threshold, __global float* truncated)
{
    const int i = (int)get_global_id(0);
    truncated[i] = truncateDerivative(derivatives[i], threshold);
}

__kernel void convert_global_voxel(__global const float* points, const uint volumeRes, const float volumeSize,
                                   __global float* voxels)
{
    const int i = (int)get_global_id(0);
    vstore3(convertGlobalVoxel(vload3(i, points), volumeRes, volumeSize), i, voxels);
}

__kernel void convert_voxel_global(__global const float* voxels, const uint volumeRes, const float volumeSize,
                                   __global float* points)
{
    const int i = (int)get_global_id(0);
    vstore3(convertVoxelGlobal(vload3(i, voxels), volumeRes, volumeSize), i, points);
}

__kernel void project_point(__global const float* points, const float3x3 k, __global float* pixels)
{
    const int i = (int)get_global_id(0);
    vstore2(projectPoint(vload3(i, points), k), i, pixels);
}

__kernel void multiply_matrix_vector(__global const float* vectors, const float3x3 m, __global float* products)
{
    const int i = (int)get_global_id(0);
    vstore3(mulMV3(m, vload3(i, vectors)), i, products);
}

__kernel void transform_vector(__global const float* points, const float4x4 m, __global float* transformed)
{
    const int i = (int)get_global_id(0);
    vstore3(transformVector(m, vload3(i, points)), i, transformed);
}

__kernel void transform_normal(__global const float* directions, const float4x4 m, __global float* transformed)
{
    const int i = (int)get_global_id(0);
    vstore3(transformNormal(m, vload3(i, directions)), i, transformed);
}
