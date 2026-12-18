// Raw sensor depth to metres, depth = raw * metresPerUnit (raw 0: no measurement). Invalid depths
// (see isValidDepth) become NaN.
__kernel void depth_from_raw(__global const ushort* restrict raw, __global float* restrict depth,
                             const float metresPerUnit, const float depthMin, const float depthMax, const uint w,
                             const uint h)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= w || y >= h)
        return;

    const uint i = x + w * y;
    const float metres = (float)raw[i] * metresPerUnit;
    depth[i] = isValidDepth(metres, depthMin, depthMax) ? metres : NAN;
}

// 8-bit colors, blue, green and red byte of each pixel, to planar RGB in [0, 1]
__kernel void colors_from_bgr(__global const uchar* restrict bgr, __global float* restrict colors, const uint w,
                              const uint h)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= w || y >= h)
        return;

    const uint i = x + w * y;
    const uchar3 pixel = vload3(i, bgr);
    store3(colors, i, w * h, (float3)((float)pixel.z, (float)pixel.y, (float)pixel.x) * (1.f / 255.f));
}
