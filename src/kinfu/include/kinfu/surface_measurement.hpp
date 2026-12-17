#pragma once

#include <string_view>

#include <CL/opencl.hpp>

#include "kinfu/intrinsics.hpp"

namespace kinfu {

// The vertex and normal maps of a depth image in its camera frame. Both maps are planar: the x
// components of all pixels in row-major order, then the y components, then the z components.
// Invalid vertices and normals are NaN, normals point away from the camera. A normal is the cross
// product of the central differences of the vertices, every component of a difference limited to
// derivativeTruncation [m]. Owns its kernels and maps, which are allocated once for the image size.
// Not thread-safe.
class SurfaceMeasurement {
public:
    // Builds the program of the kernels for device. extraOptions are appended to the build options
    // (e.g. -Werror).
    [[nodiscard]] static cl::Program buildProgram(const cl::Context& context, const cl::Device& device,
                                                  std::string_view extraOptions = {});

    // program: built by buildProgram for the device of queue. Throws if the device cannot run the
    // kernels or allocate the maps.
    SurfaceMeasurement(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
                       const Intrinsics& intrinsics, float derivativeTruncation);
    // A copy would share the device buffers
    SurfaceMeasurement(const SurfaceMeasurement&) = delete;
    SurfaceMeasurement& operator=(const SurfaceMeasurement&) = delete;
    SurfaceMeasurement(SurfaceMeasurement&&) = default;
    SurfaceMeasurement& operator=(SurfaceMeasurement&&) = default;
    ~SurfaceMeasurement() = default;

    // Computes the maps of depth, an image of the size of the intrinsics in metres with NaN where
    // invalid (see InputFrame).
    void compute(const cl::Buffer& depth);

    [[nodiscard]] const cl::Buffer& vertices() const { return vertices_; }
    [[nodiscard]] const cl::Buffer& normals() const { return normals_; }

private:
    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    float derivativeTruncation_;
    cl_float16 inverseCameraMatrix_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl_float16, cl_uint, cl_uint> vertexMap_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl_float, cl_uint, cl_uint> normalMap_;
    cl::Buffer vertices_;
    cl::Buffer normals_;
};

} // namespace kinfu
