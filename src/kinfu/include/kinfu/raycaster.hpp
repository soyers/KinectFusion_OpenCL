#pragma once

#include <string_view>

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "kinfu/intrinsics.hpp"
#include "kinfu/tsdf_volume.hpp"

namespace kinfu {

// Predicts the surface that a camera sees in a TsdfVolume: the vertex, normal, depth and color maps
// of the surface, in the camera frame. Vertices and normals are planar like those of
// SurfaceMeasurement, colors planar RGB in [0, 1]. Pixels without surface have NaN vertices,
// normals and depths and black colors. Normals are NaN where the neighbourhood of the surface is not
// completely observed. Owns its kernel and maps, which are allocated once for the image size. Not
// thread-safe.
class Raycaster {
public:
    // Builds the program of the kernel for device. extraOptions are appended to the build options
    // (e.g. -Werror).
    [[nodiscard]] static cl::Program buildProgram(const cl::Context& context, const cl::Device& device,
                                                  std::string_view extraOptions = {});

    // program: built by buildProgram for the device of queue. Throws if the device cannot run the
    // kernel or allocate the maps.
    Raycaster(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
              const Intrinsics& intrinsics);
    // A copy would share the device buffers
    Raycaster(const Raycaster&) = delete;
    Raycaster& operator=(const Raycaster&) = delete;
    Raycaster(Raycaster&&) = default;
    Raycaster& operator=(Raycaster&&) = default;
    ~Raycaster() = default;

    // Predicts the surface of volume seen by the camera at the pose T_volume_camera
    void raycast(const TsdfVolume& volume, const Eigen::Isometry3d& T_volume_camera);

    [[nodiscard]] const cl::Buffer& vertices() const { return vertices_; }
    [[nodiscard]] const cl::Buffer& normals() const { return normals_; }
    [[nodiscard]] const cl::Buffer& depth() const { return depth_; }
    [[nodiscard]] const cl::Buffer& colors() const { return colors_; }

private:
    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    cl_float16 inverseCameraMatrix_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl_float16, cl_float16,
                      cl_float16, cl_uint, cl_uint, cl_uint, cl_float>
        raycast_;
    cl::Buffer vertices_;
    cl::Buffer normals_;
    cl::Buffer depth_;
    cl::Buffer colors_;
};

} // namespace kinfu
