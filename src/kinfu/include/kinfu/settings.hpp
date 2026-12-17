#pragma once

#include "kinfu/depth_range.hpp"

namespace kinfu {

// The TSDF volume, see TsdfVolume
struct TsdfSettings {
    int resolution = 256;        // voxels along each axis
    float size = 3.f;            // [m], side of the cube, centred at the origin of the volume frame
    float maxTruncation = 0.03f; // [m], samples farther behind the surface are not fused
    float minTruncation = 0.03f; // [m], samples farther in front of the surface are truncated to -1
    float maxWeight = 128.f;     // limit of the accumulated weight, so that the model can still adapt
};

// The parameters of the reconstruction. The defaults suit the Kinect of the TUM RGB-D benchmark.
struct Settings {
    TsdfSettings volume{};
    DepthRange depthRange{};                 // of the measured depths that are used
    float normalDerivativeTruncation = 0.3f; // [m], see SurfaceMeasurement
};

} // namespace kinfu
