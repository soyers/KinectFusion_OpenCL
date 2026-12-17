#pragma once

#include <string_view>

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "kinfu/intrinsics.hpp"

namespace kinfu {

struct TsdfSettings {
    int resolution = 256;        // voxels along each axis
    float size = 3.f;            // [m], side of the cube, centred at the origin of the volume frame
    float maxTruncation = 0.03f; // [m], samples farther behind the surface are not fused
    float minTruncation = 0.03f; // [m], samples farther in front of the surface are truncated to -1
    float maxWeight = 128.f;     // limit of the accumulated weight, so that the model can still adapt
};

// The truncated signed distance function of the reconstructed surface on a regular voxel grid, with
// a weight and a color per voxel. Voxel (x, y, z) lies at the point (x, y, z) size / resolution -
// size / 2 of the volume frame. Distances are in units of the truncation, negative in front of the
// surface, NaN for voxels that were never observed. Colors are RGB in [0, 1]. The buffers are
// planar (colors: all red values, then all green, then all blue) and indexed x + resolution (y +
// resolution z). Owns its kernel and buffers, which are allocated once. Not thread-safe.
class TsdfVolume {
public:
    // The largest resolution: the kernels index the colors, 3 resolution^3 values, with 32-bit unsigned
    // integers
    static constexpr int kMaxResolution = 1024;

    // Builds the program of the kernel for device. extraOptions are appended to the build options
    // (e.g. -Werror).
    [[nodiscard]] static cl::Program buildProgram(const cl::Context& context, const cl::Device& device,
                                                  std::string_view extraOptions = {});

    // An empty volume. program: built by buildProgram for the device of queue. Throws if the
    // device cannot run the kernel or allocate the buffers.
    TsdfVolume(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
               const TsdfSettings& settings);
    // A copy would share the device buffers
    TsdfVolume(const TsdfVolume&) = delete;
    TsdfVolume& operator=(const TsdfVolume&) = delete;
    TsdfVolume(TsdfVolume&&) = default;
    TsdfVolume& operator=(TsdfVolume&&) = default;
    ~TsdfVolume() = default;

    // Fuses a depth image in metres (NaN where invalid) and its colors (planar RGB in [0, 1]),
    // seen by a camera with intrinsics at the pose T_volume_camera. Voxels less than 1 cm in front of
    // the camera are not fused.
    void integrate(const cl::Buffer& depth, const cl::Buffer& colors, const Intrinsics& intrinsics,
                   const Eigen::Isometry3d& T_volume_camera);

    [[nodiscard]] const TsdfSettings& settings() const { return settings_; }
    [[nodiscard]] const cl::Buffer& values() const { return values_; }
    [[nodiscard]] const cl::Buffer& weights() const { return weights_; }
    [[nodiscard]] const cl::Buffer& colors() const { return colors_; }

private:
    cl::CommandQueue queue_;
    TsdfSettings settings_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl_float16, cl_float16, cl_float,
                      cl_float, cl_float, cl_uint, cl_uint, cl_uint, cl_float>
        integrate_;
    cl::Buffer values_;
    cl::Buffer weights_;
    cl::Buffer colors_;
};

} // namespace kinfu
