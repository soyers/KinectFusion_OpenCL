#pragma once

#include <cstdint>
#include <string_view>

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "kinfu/intrinsics.hpp"
#include "kinfu/tsdf_volume.hpp"

namespace kinfu {

// Predicts the surface that a camera sees in a TsdfVolume: the vertex, normal, depth and color maps
// of the surface, in the camera frame. Vertices and normals are planar like those of
// VertexNormalPyramid, colors planar RGB in [0, 1]. Pixels without surface have NaN vertices,
// normals and depths and black colors. Normals are NaN where the neighbourhood of the surface is not
// completely observed. Owns its kernel and maps, which are allocated once for the image size and for one or
// several images, each planar and one after the other in the buffers. Not thread-safe.
class Raycaster {
public:
    // A raycast samples the TSDF at ceil(sqrt(3) resolution) + 1 steps along the ray of a pixel at
    // most, the diagonal of the volume. kMaxSteps limits the steps of all pixels of a raycast and so
    // the time of its dispatch, which no timeout can stop: on the integrated Radeon of a Ryzen 5 7430U,
    // which is also the display GPU, a step takes about 0.3 ns for 640 x 480 pixels and resolution 256,
    // and more where neighbouring rays are further apart in the volume (up to 1.1 ns at resolution 512),
    // so a raycast at the limit takes a few seconds.
    static constexpr std::uint64_t kMaxSteps = std::uint64_t{1} << 32;

    // Throws std::invalid_argument if a raycast of a volume of resolution into an image of the size of
    // intrinsics could take more than kMaxSteps steps. Images of 1920 x 1080 pixels allow every
    // resolution up to TsdfVolume::kMaxResolution, images of 3840 x 2160 pixels resolutions up to 297.
    static void checkSteps(const Intrinsics& intrinsics, int resolution);

    // Builds the program of the kernel for device. extraOptions are appended to the build options
    // (e.g. -Werror).
    [[nodiscard]] static cl::Program buildProgram(const cl::Context& context, const cl::Device& device,
                                                  std::string_view extraOptions = {});

    // program: built by buildProgram for the device of queue. images: the number of images that the maps
    // hold. Throws std::invalid_argument for invalid intrinsics or a number of images that is not positive or
    // too large for the indices of the kernel, and gpu::Error if the device cannot allocate the maps or run
    // the kernel.
    Raycaster(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
              const Intrinsics& intrinsics, int images = 1);
    // A copy would share the device buffers
    Raycaster(const Raycaster&) = delete;
    Raycaster& operator=(const Raycaster&) = delete;
    Raycaster(Raycaster&&) = default;
    Raycaster& operator=(Raycaster&&) = default;
    ~Raycaster() = default;

    // Predicts the surface of volume seen by the camera at the pose T_volume_camera, in the maps of the image
    // of that index. Throws std::invalid_argument if there is no such image or the raycast could take more
    // than kMaxSteps steps (see checkSteps).
    void raycast(const TsdfVolume& volume, const Eigen::Isometry3d& T_volume_camera, int image = 0);

    [[nodiscard]] const Intrinsics& intrinsics() const { return intrinsics_; }
    [[nodiscard]] const cl::Buffer& vertices() const { return vertices_; }
    [[nodiscard]] const cl::Buffer& normals() const { return normals_; }
    [[nodiscard]] const cl::Buffer& depth() const { return depth_; }
    [[nodiscard]] const cl::Buffer& colors() const { return colors_; }

private:
    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    int images_;
    cl_float16 inverseCameraMatrix_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl_float16, cl_float16,
                      cl_float16, cl_uint, cl_uint, cl_uint, cl_float, cl_uint>
        raycast_;
    cl::Buffer vertices_;
    cl::Buffer normals_;
    cl::Buffer depth_;
    cl::Buffer colors_;
};

} // namespace kinfu
