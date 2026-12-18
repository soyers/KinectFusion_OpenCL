// Limits the magnitude of a derivative to threshold
inline float truncateDerivative(const float dev, const float threshold)
{
    return threshold < fabs(dev) ? threshold * sign(dev) : dev;
}

// Normal map of a vertex map: the normalized cross product of the central differences of the
// vertices in x and in y, every component of a difference limited to derivativeTrunc. The
// neighbours are clamped to the image. Normals point away from the camera. They are NaN where the
// vertex or a neighbour is invalid, and where the differences are parallel (e.g. in an image one
// pixel wide), whose cross product of zero normalize() would return as a normal of zero length.
__kernel void normal_map(__global float* restrict normals, __global const float* restrict vertices,
                         const float derivativeTrunc, const uint w, const uint h)
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);
    if (x >= w || y >= h)
        return;

    const uint n = w * h;
    const uint left = x > 0 ? x - 1 : 0;
    const uint up = y > 0 ? y - 1 : 0;
    const uint right = min(x + 1, w - 1);
    const uint down = min(y + 1, h - 1);
    const float3 xr = load3(vertices, right + w * y, n);
    const float3 xl = load3(vertices, left + w * y, n);
    const float3 yr = load3(vertices, x + w * down, n);
    const float3 yl = load3(vertices, x + w * up, n);

    float3 dx = (xr - xl) / 2.0f;
    float3 dy = (yr - yl) / 2.0f;
    dx.x = truncateDerivative(dx.x, derivativeTrunc);
    dx.y = truncateDerivative(dx.y, derivativeTrunc);
    dx.z = truncateDerivative(dx.z, derivativeTrunc);
    dy.x = truncateDerivative(dy.x, derivativeTrunc);
    dy.y = truncateDerivative(dy.y, derivativeTrunc);
    dy.z = truncateDerivative(dy.z, derivativeTrunc);
    const float3 normal = cross(dx, dy);
    // Written so that NaN fails it
    const bool valid = !isnan(vertices[x + w * y]) && dot(normal, normal) > 0.f;
    store3(normals, x + w * y, n, valid ? normalize(normal) : (float3)(NAN, NAN, NAN));
}
