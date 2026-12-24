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
    // (constant velocity) instead of from no motion, see Pipeline::processFrame. Off by default: on
    // fr1/desk it led the ICP into a wrong alignment that passed its checks (docs/benchmarks.md).
    // Along the directions that the degeneracy threshold of the solver freezes (see
    // IcpSolverSettings), the motion of the frame before is carried forward unchanged.
    bool constantVelocity = false;
    // Whether the pipeline searches for the camera in the volume when its tracking has failed or got much
    // worse, see Pipeline::processFrame. A run without either is the same with and without it.
    bool relocalization = true;
};

} // namespace kinfu
