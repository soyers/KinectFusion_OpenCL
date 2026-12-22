#pragma once

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "host_maps.hpp"
#include "icp_solver.hpp"
#include "kernels/icp_layout.h"
#include "kinfu/icp.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"
#include "test_common.hpp"

namespace kinfu::test {

// Handles of the OpenCL device of the other kernel tests and of the programs of the tracking, those
// of openclEnvironment, which builds them once per binary with kProgramOptions.
struct TrackingEnvironment {
    cl::Device device;
    cl::Context context;
    cl::CommandQueue queue;    // in order, without profiling
    cl::Program preprocessing; // Preprocessing::buildProgram
    cl::Program icp;           // Icp::buildProgram, with the largest work-group size the device supports
};

// Prints the work-group size of the ICP reduction once.
const TrackingEnvironment& trackingEnvironment();

void upload(const cl::CommandQueue& queue, const VertexNormalPyramid::Level& level, const HostMaps& maps);
[[nodiscard]] HostMaps download(const cl::CommandQueue& queue, const VertexNormalPyramid::Level& level);

// The state after a single iteration of icp on level, started at T_prev_camera
[[nodiscard]] IcpState iterateOnce(Icp& icp, const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                                   int level, const Eigen::Isometry3d& T_prev_camera);

// The sums of the last iteration of state, for the solver on the host
[[nodiscard]] IcpSums sumsOf(const IcpState& state);

// The pose of state as the kernels computed it, its rotation orthonormal up to the rounding of float
[[nodiscard]] Eigen::Isometry3d poseOf(const IcpState& state);

} // namespace kinfu::test
