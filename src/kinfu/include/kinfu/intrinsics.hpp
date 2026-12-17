#pragma once

namespace kinfu {

// Pinhole camera of a depth image: pixel (u, v) with depth z is the camera-frame point
// z ((u - cx) / fx, (v - cy) / fy, 1), so pixel centres lie at integer coordinates.
struct Intrinsics {
    float fx;
    float fy;
    float cx;
    float cy;
    int width;
    int height;

    // Camera of pyramid level l, whose pixel (u, v) is centred on pixel (2^l u, 2^l v) of
    // level 0 (centre sampling). Since (2^l u - cx) / fx = (u - cx / 2^l) / (fx / 2^l),
    // scaling all four parameters by 2^-l is exact.
    [[nodiscard]] constexpr Intrinsics level(int l) const
    {
        const float scale = 1.f / static_cast<float>(1 << l);
        return {fx * scale, fy * scale, cx * scale, cy * scale, width >> l, height >> l};
    }
};

} // namespace kinfu
