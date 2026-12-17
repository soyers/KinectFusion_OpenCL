// Vertex map of a depth image: the point v = d K^-1 (x, y, 1) in the camera frame for every pixel
// (x, y) with depth d, NaN where the depth is NaN.
__kernel void vertex_map(__global float* restrict vertices, __global const float* restrict depth, const Matrix4 kInv,
                         const uint w, const uint h)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= w || y >= h)
        return;

    const uint i = x + w * y;
    const float3 screen = mulMV3(kInv, (float3)((float)x, (float)y, 1.f));
    store3(vertices, i, w * h, screen * depth[i]);
}
