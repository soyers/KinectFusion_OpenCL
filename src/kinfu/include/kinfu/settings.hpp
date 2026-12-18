#pragma once

#include "kinfu/depth_range.hpp"
#include "kinfu/icp_settings.hpp"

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
    DepthRange depthRange{}; // of the measured depths that are used
    IcpSettings icp{};       // of the tracking of the camera
    // Whether the tracking of a frame starts from the motion of the camera in the frame before
    // (constant velocity) instead of from no motion, see Pipeline::processFrame
    bool constantVelocity = false;
};

} // namespace kinfu
