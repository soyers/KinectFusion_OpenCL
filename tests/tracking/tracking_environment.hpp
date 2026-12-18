#pragma once

#include <CL/opencl.hpp>

#include "host_maps.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"
#include "test_common.hpp"

namespace kinfu::test {

// The OpenCL device of the other kernel tests (openclEnvironment, which also holds the programs of
// the components of the pipeline) with the programs of the tracking, built once per binary with
// kProgramOptions.
struct TrackingEnvironment {
    // Handles of openclEnvironment().device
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

} // namespace kinfu::test
