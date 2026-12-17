#pragma once

#include <cstdint>
#include <span>

namespace kinfu {

// A frame of an RGB-D camera as the sensor delivers it: row-major images of width x height pixels.
struct DepthFrameView {
    std::span<const std::uint16_t> depth; // raw / depthScale metres, 0: no measurement
    float depthScale = 0.f;               // raw depth units per metre, e.g. 5000 in the TUM RGB-D benchmark
    std::span<const std::uint8_t> bgr;    // blue, green and red byte of each pixel, empty without colors
    int width = 0;
    int height = 0;
};

} // namespace kinfu
