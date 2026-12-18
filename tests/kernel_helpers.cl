// Test kernels that evaluate device functions of the reconstruction kernels for
// test_kernel_helpers.cpp, one input per work-item. Built with common.cl, normal_map.cl and
// raycast_volume.cl in front.
// Points, directions and pixels are stored as consecutive components (vload3, vstore2).

__kernel void is_valid_depth(__global const float* depths, const float depthMin, const float depthMax,
                             __global float* valid)
{
    const int i = (int)get_global_id(0);
    valid[i] = isValidDepth(depths[i], depthMin, depthMax) ? 1.f : 0.f;
}

__kernel void truncate_derivative(__global const float* derivatives, const float threshold, __global float* truncated)
{
    const int i = (int)get_global_id(0);
    truncated[i] = truncateDerivative(derivatives[i], threshold);
}

// Rays as origin and direction; the intersection as (1, tNear, tFar), or 0 if the ray misses the box
__kernel void intersect_box(__global const float* rays, const float boxMin, const float boxMax,
                            __global float* intersections)
{
    const int i = (int)get_global_id(0);
    float tNear;
    float tFar;
    const bool hit = intersectBox(vload3(2 * i, rays), vload3(2 * i + 1, rays), boxMin, boxMax, &tNear, &tFar);
    vstore3(hit ? (float3)(1.f, tNear, tFar) : (float3)(0.f, 0.f, 0.f), i, intersections);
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

__kernel void project_point(__global const float* points, const Matrix4 k, __global float* pixels)
{
    const int i = (int)get_global_id(0);
    vstore2(projectPoint(vload3(i, points), k), i, pixels);
}

__kernel void multiply_matrix_vector(__global const float* vectors, const Matrix4 m, __global float* products)
{
    const int i = (int)get_global_id(0);
    vstore3(mulMV3(m, vload3(i, vectors)), i, products);
}

__kernel void transform_vector(__global const float* points, const Matrix4 m, __global float* transformed)
{
    const int i = (int)get_global_id(0);
    vstore3(transformVector(m, vload3(i, points)), i, transformed);
}

__kernel void transform_normal(__global const float* directions, const Matrix4 m, __global float* transformed)
{
    const int i = (int)get_global_id(0);
    vstore3(transformNormal(m, vload3(i, directions)), i, transformed);
}
