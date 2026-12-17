#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

#include <CL/opencl.hpp>
#include <gtest/gtest.h>

#include "kinfu/gpu/device.hpp"
#include "kinfu/input_frame.hpp"
#include "kinfu/raycaster.hpp"
#include "kinfu/surface_measurement.hpp"
#include "kinfu/tsdf_volume.hpp"

namespace kinfu::test {

// The tests build every program with warnings as errors
inline constexpr const char* kProgramOptions = "-Werror";

// OpenCL objects shared by all tests of a binary (building the programs takes a while on PoCL)
struct OpenclEnvironment {
    gpu::Device device;
    cl::Program inputFrame;         // InputFrame::buildProgram
    cl::Program surfaceMeasurement; // SurfaceMeasurement::buildProgram
    cl::Program tsdfVolume;         // TsdfVolume::buildProgram
    cl::Program raycaster;          // Raycaster::buildProgram
};

// The device named by KINFU_OPENCL_DEVICE, otherwise the first GPU, otherwise the first device (a
// run meant for a particular device must name it, so that it fails instead of falling back to
// another device), with the programs of the components built with kProgramOptions. Prints the
// device once.
inline const OpenclEnvironment& openclEnvironment()
{
    static const OpenclEnvironment environment = [] {
        gpu::Device device({.name = gpu::deviceNameFromEnvironment()});
        std::cout << "OpenCL device: " << device.device().getInfo<CL_DEVICE_NAME>() << std::endl;
        // Handles of their own: device is moved into the environment before the programs are built
        const cl::Context context = device.context();
        const cl::Device clDevice = device.device();
        return OpenclEnvironment{std::move(device),
                                 InputFrame::buildProgram(context, clDevice, kProgramOptions),
                                 SurfaceMeasurement::buildProgram(context, clDevice, kProgramOptions),
                                 TsdfVolume::buildProgram(context, clDevice, kProgramOptions),
                                 Raycaster::buildProgram(context, clDevice, kProgramOptions)};
    }();
    return environment;
}

inline const cl::Context& testContext()
{
    return openclEnvironment().device.context();
}

inline const cl::CommandQueue& testQueue()
{
    return openclEnvironment().device.queue();
}

inline InputFrame makeInputFrame(const Intrinsics& intrinsics, float depthTruncation)
{
    return {testContext(), testQueue(), openclEnvironment().inputFrame, intrinsics, depthTruncation};
}

inline SurfaceMeasurement makeSurfaceMeasurement(const Intrinsics& intrinsics, float derivativeTruncation)
{
    return {testContext(), testQueue(), openclEnvironment().surfaceMeasurement, intrinsics, derivativeTruncation};
}

inline TsdfVolume makeTsdfVolume(const TsdfSettings& settings)
{
    return {testContext(), testQueue(), openclEnvironment().tsdfVolume, settings};
}

inline Raycaster makeRaycaster(const Intrinsics& intrinsics)
{
    return {testContext(), testQueue(), openclEnvironment().raycaster, intrinsics};
}

inline float percentile(const std::vector<float>& values, float p)
{
    if (values.empty()) return std::nanf("");
    std::vector<float> sorted(values);
    std::sort(sorted.begin(), sorted.end());
    size_t idx = static_cast<size_t>(p * (sorted.size() - 1) + 0.5f);
    return sorted[std::min(idx, sorted.size() - 1)];
}

} // namespace kinfu::test
