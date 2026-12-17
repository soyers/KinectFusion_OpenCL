// Vertex map of a depth image: the point v = d K^-1 (x, y, 1) in the camera frame for every pixel
// (x, y) with depth d. Sets the invalid depths (see isValidDepth) to NaN, their vertices are NaN.
__kernel void vertex_map(__global float* restrict vertices, __global float* restrict depth, const Matrix4 kInv,
                         const float depthTrunc, const uint w, const uint h)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= w || y >= h)
        return;

    const uint i = x + w * y;
    float3 vertex;
    if (!isValidDepth(depth[i], depthTrunc)) {
        depth[i] = NAN;
        vertex = (float3)(NAN, NAN, NAN);
    } else {
        const float3 screen = mulMV3(kInv, (float3)((float)x, (float)y, 1.f));
        vertex = screen * depth[i];
    }
    store3(vertices, i, w * h, vertex);
}
