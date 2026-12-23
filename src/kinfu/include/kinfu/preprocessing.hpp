#pragma once

#include <array>
#include <string_view>
#include <vector>

#include <CL/opencl.hpp>

#include "kinfu/intrinsics.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"

namespace kinfu {

// Bilateral filter of the current depth: 13 x 13 window, spatial and range standard deviation.
inline constexpr int kBilateralRadius = 6;
inline constexpr float kBilateralSigmaSpatial = 4.5f; // [px]
inline constexpr float kBilateralSigmaRange = 0.03f;  // [m]

// Pyramid downsampling only averages samples within this depth band around the centre sample,
// so that depth edges are not blurred.
inline constexpr float kPyramidDepthBand = 3.f * kBilateralSigmaRange; // [m]

// Normals are rejected across depth steps that neither a surface whose normal is inclined by up
// to kMaxSurfaceSlopeDeg to the viewing ray (a depth step of about z tan(theta) / f per pixel)
// nor three disparity quantization steps of a Kinect explain. One step of 1/8 px disparity is
// z^2 / (8 fb) with fb = 43.5 px m, about kDepthNoiseCoefficient z^2. With 0.065 px disparity
// noise on top of the quantization, as in the tests' noise model, a depth has a standard
// deviation of about 0.6 steps and the difference of two neighbouring depths about 0.85, so three
// steps are about 3.5 standard deviations of a raw difference; the filtered depths the test sees,
// and the slope term added to it, leave a larger margin.
inline constexpr float kMaxSurfaceSlopeDeg = 80.f;
inline constexpr float kDepthNoiseCoefficient = 2.85e-3f; // [1/m]

// Turns the metric depth of the current frame (InputFrame::depth) into the current-frame
// vertex/normal pyramid and the model's raycast vertex/normal maps into the model pyramid, both
// with centre sampling (Intrinsics::level). Owns its kernels and intermediate buffers, which are
// allocated once for the image size. Not thread-safe.
class Preprocessing {
public:
    // Builds the program of the preprocessing kernels (kernels/preprocessing.cl) for device. The
    // radius of the bilateral filter and the work-group size of the image kernels, which together
    // fix the filter's tile in local memory, are compile-time constants of the program, so host and
    // kernels cannot disagree. extraOptions are appended to the build options (e.g. -Werror).
    [[nodiscard]] static cl::Program buildProgram(const cl::Context& context, const cl::Device& device,
                                                  std::string_view extraOptions = {});

    // program: built by buildProgram for the device of queue. Throws std::invalid_argument for
    // invalid intrinsics or an image too small for the pyramid, and gpu::Error if the device cannot
    // run the image kernels in their work-groups or allocate the buffers.
    Preprocessing(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
                  const Intrinsics& intrinsics);
    // A copy would share the intermediate buffers
    Preprocessing(const Preprocessing&) = delete;
    Preprocessing& operator=(const Preprocessing&) = delete;
    Preprocessing(Preprocessing&&) = default;
    Preprocessing& operator=(Preprocessing&&) = default;
    ~Preprocessing() = default;

    // Computes the bilateral-filtered depth pyramid of depth, the metric depth of the current
    // frame (width x height of the intrinsics, NaN where invalid, see InputFrame::depth), and from
    // it the vertex and normal maps of all levels of current. If events is given, the events of all
    // enqueued commands are appended (for profiling).
    void computeCurrent(const cl::Buffer& depth, VertexNormalPyramid& current,
                        std::vector<cl::Event>* events = nullptr);

    // Computes levels 1.. of the first images of model from its level 0, the raycast vertex and normal maps.
    void computeModel(VertexNormalPyramid& model, int images = 1, std::vector<cl::Event>* events = nullptr);

private:
    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl_uint, cl_uint, cl_float, cl_float> bilateralFilter_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl_uint, cl_uint, cl_uint, cl_uint, cl_float> depthPyramidDown_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl::Buffer, cl_uint, cl_uint, cl_float4, cl_float2, cl_float>
        vertexNormalMap_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl_uint, cl_uint, cl_uint, cl_uint, cl_float>
        modelPyramidDown_;
    std::array<cl::Buffer, kPyramidLevels> filtered_;
};

} // namespace kinfu
