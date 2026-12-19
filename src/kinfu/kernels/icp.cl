/* Projective data association and reduction of the point-to-plane normal equations for one
 * ICP iteration. Built by Icp::buildProgram with common.cl and icp_layout.h prepended and
 * -DICP_WG=<work-group size>, a power of two of at least ICP_LAYOUT_SIZE.
 *
 * Maps are planar (x components of all pixels, then y, then z, see load3); invalid entries are
 * NaN. Every rejection test is written so that NaN fails it.
 */

/* Adds the contribution of current pixel i (see icp_layout.h) to sums.
 *
 * The current vertex and normal are transformed into the model frame, v = R v_cur + t and
 * n = R n_cur, with the rows (R | t) of the pose in row0..row2, and v is projected into the model
 * image. The pixel is an inlier if both points
 * and normals are valid, v lies in front of the camera and projects into the image,
 * |v - v_m| <= maxDistance and the normals differ by at most the angle whose cosine is
 * minCosAngle.
 *
 * The transformation is written out instead of using transformVector and transformNormal of
 * common.cl, which round differently (a dot product of four components, normalized normals), and
 * the projection rounds with convert_int_rte where the kernels of the reconstruction use
 * floor(x + 0.5f). Unifying either changes the results of the ICP, so it needs new golden outputs.
 */
void accumulatePixel(float* sums, const uint i, __global const float* restrict currentVertices,
                     __global const float* restrict currentNormals, __global const float* restrict modelVertices,
                     __global const float* restrict modelNormals, const uint width, const uint height,
                     const float4 row0, const float4 row1, const float4 row2, const float4 intrinsics,
                     const float maxDistance, const float minCosAngle)
{
    const uint pixels = width * height;
    const float3 vc = load3(currentVertices, i, pixels);
    const float3 nc = load3(currentNormals, i, pixels);
    if (!(vc.z > 0.f) || isnan(nc.x))
        return;
    sums[ICP_VALID] += 1.f;

    const float3 v = (float3)(dot(row0.xyz, vc) + row0.w, dot(row1.xyz, vc) + row1.w, dot(row2.xyz, vc) + row2.w);
    if (!(v.z > 0.f))
        return;
    /* Projection, bounds-checked in float: convert_int_rte of anything outside
     * [-0.5, size - 0.5) would leave the image, and of NaN or huge values is undefined. */
    const float u = intrinsics.x * v.x / v.z + intrinsics.z;
    const float w = intrinsics.y * v.y / v.z + intrinsics.w;
    if (!(u >= -0.5f && u < (float)width - 0.5f && w >= -0.5f && w < (float)height - 0.5f))
        return;
    const uint j = (uint)convert_int_rte(w) * width + (uint)convert_int_rte(u);

    const float3 vm = load3(modelVertices, j, pixels);
    const float3 nm = load3(modelNormals, j, pixels);
    const float3 d = vm - v;
    if (!(dot(d, d) <= maxDistance * maxDistance))
        return;
    const float3 n = (float3)(dot(row0.xyz, nc), dot(row1.xyz, nc), dot(row2.xyz, nc));
    if (!(dot(n, nm) >= minCosAngle))
        return;

    /* J = (c, n_m) with c = v x n_m. Written out with constant indices: Mesa does not unroll a
     * loop over the upper triangle (its inner trip count varies), and the dynamically indexed
     * sums then live in scratch memory instead of registers, which made the reduction three
     * times slower on an AMD iGPU. */
    const float r = dot(nm, d);
    const float3 c = cross(v, nm);
    sums[ICP_A + 0] += c.x * c.x;
    sums[ICP_A + 1] += c.x * c.y;
    sums[ICP_A + 2] += c.x * c.z;
    sums[ICP_A + 3] += c.x * nm.x;
    sums[ICP_A + 4] += c.x * nm.y;
    sums[ICP_A + 5] += c.x * nm.z;
    sums[ICP_A + 6] += c.y * c.y;
    sums[ICP_A + 7] += c.y * c.z;
    sums[ICP_A + 8] += c.y * nm.x;
    sums[ICP_A + 9] += c.y * nm.y;
    sums[ICP_A + 10] += c.y * nm.z;
    sums[ICP_A + 11] += c.z * c.z;
    sums[ICP_A + 12] += c.z * nm.x;
    sums[ICP_A + 13] += c.z * nm.y;
    sums[ICP_A + 14] += c.z * nm.z;
    sums[ICP_A + 15] += nm.x * nm.x;
    sums[ICP_A + 16] += nm.x * nm.y;
    sums[ICP_A + 17] += nm.x * nm.z;
    sums[ICP_A + 18] += nm.y * nm.y;
    sums[ICP_A + 19] += nm.y * nm.z;
    sums[ICP_A + 20] += nm.z * nm.z;
    sums[ICP_B + 0] += c.x * r;
    sums[ICP_B + 1] += c.y * r;
    sums[ICP_B + 2] += c.z * r;
    sums[ICP_B + 3] += nm.x * r;
    sums[ICP_B + 4] += nm.y * r;
    sums[ICP_B + 5] += nm.z * r;
    sums[ICP_RESIDUAL_SQUARED] += r * r;
    sums[ICP_INLIERS] += 1.f;
    sums[ICP_DEPTH] += v.z;
}

/* Sums the contributions of all pixels of one pyramid level at the pose T_prev_camera. Each
 * work-item accumulates a grid-stride subset of the pixels in private memory. The work-group
 * then reduces its sums in local memory and leaves them in
 * partialSums[group * ICP_LAYOUT_SIZE + component]; the host adds the partial sums of all groups
 * in double. intrinsics = (fx, fy, cx, cy) of the level. */
__kernel __attribute__((reqd_work_group_size(ICP_WG, 1, 1))) void icp_reduce(
    __global const float* restrict currentVertices, __global const float* restrict currentNormals,
    __global const float* restrict modelVertices, __global const float* restrict modelNormals, const uint width,
    const uint height, const Matrix4 pose, const float4 intrinsics, const float maxDistance, const float minCosAngle,
    __global float* restrict partialSums)
{
    float sums[ICP_LAYOUT_SIZE];
    for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
        sums[k] = 0.f;

    const uint pixels = width * height;
    for (uint i = (uint)get_global_id(0); i < pixels; i += (uint)get_global_size(0))
        accumulatePixel(sums, i, currentVertices, currentNormals, modelVertices, modelNormals, width, height, pose.row0,
                        pose.row1, pose.row2, intrinsics, maxDistance, minCosAngle);

    /* Local memory holds the sums of only ICP_LOCAL_SUMS(ICP_WG) work-items, the first slice of
     * the work-group: the other slices add theirs to it one after the other, then a tree reduces
     * the first slice (log2 of its size barriers). With a quarter of the local memory of a tree
     * over all work-items, more work-groups fit on a compute unit and hide more of the memory
     * latency of the accumulation. */
    __local float partial[ICP_LAYOUT_SIZE][ICP_LOCAL_SUMS(ICP_WG)];
    const int lid = (int)get_local_id(0);
    const int slot = lid % ICP_LOCAL_SUMS(ICP_WG);
    const int slice = lid / ICP_LOCAL_SUMS(ICP_WG);
    for (int s = ICP_WG / ICP_LOCAL_SUMS(ICP_WG) - 1; s > 0; --s) {
        if (slice == s)
            for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
                partial[k][slot] = sums[k];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (slice == 0)
            for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
                sums[k] += partial[k][slot];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (slice == 0)
        for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
            partial[k][slot] = sums[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = ICP_LOCAL_SUMS(ICP_WG) / 2; stride > 0; stride /= 2) {
        if (lid < stride)
            for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
                partial[k][lid] += partial[k][lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < ICP_LAYOUT_SIZE)
        partialSums[get_group_id(0) * ICP_LAYOUT_SIZE + lid] = partial[lid][0];
}
