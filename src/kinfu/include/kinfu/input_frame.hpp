#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include <CL/opencl.hpp>

#include "kinfu/depth_range.hpp"
#include "kinfu/intrinsics.hpp"

namespace kinfu {

// A frame of an RGB-D camera as the sensor delivers it: row-major images of width x height pixels.
struct DepthFrameView {
    std::span<const std::uint16_t> depth; // raw / depthScale metres, 0: no measurement
    float depthScale = 0.f;               // raw depth units per metre, e.g. 5000 in the TUM RGB-D benchmark
    std::span<const std::uint8_t> bgr;    // blue, green and red byte of each pixel, empty without colors
    int width = 0;
    int height = 0;
};

// The current frame on the device: its depth in metres, NaN where invalid, and its colors as planar
// RGB in [0, 1] (all red values in row-major order, then all green, then all blue), black for a
// frame without colors. Only the depths in its depth range are valid. The images are converted on
// the device, so only the raw images are copied. Owns its kernels and buffers, which are allocated
// once for the image size. Not thread-safe.
class InputFrame {
public:
    // Builds the program of the kernels for device. extraOptions are appended to the build options
    // (e.g. -Werror).
    [[nodiscard]] static cl::Program buildProgram(const cl::Context& context, const cl::Device& device,
                                                  std::string_view extraOptions = {});

    // Frames of the size of intrinsics. program: built by buildProgram for the device of queue.
    // Throws if the device cannot run the kernels or allocate the buffers.
    InputFrame(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
               const Intrinsics& intrinsics, const DepthRange& depthRange);
    // A copy would share the device buffers
    InputFrame(const InputFrame&) = delete;
    InputFrame& operator=(const InputFrame&) = delete;
    InputFrame(InputFrame&&) = default;
    InputFrame& operator=(InputFrame&&) = default;
    ~InputFrame() = default;

    // Copies frame to the device and converts it into depth() and colors(). Returns when the frame
    // has been copied, so it need not outlive the call.
    void upload(const DepthFrameView& frame);

    [[nodiscard]] const cl::Buffer& depth() const { return depth_; }
    [[nodiscard]] const cl::Buffer& colors() const { return colors_; }

private:
    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    DepthRange depthRange_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl_float, cl_float, cl_float, cl_uint, cl_uint> depthFromRaw_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl_uint, cl_uint> colorsFromBgr_;
    cl::Buffer rawDepth_;
    cl::Buffer bgr_;
    cl::Buffer depth_;
    cl::Buffer colors_;
};

} // namespace kinfu
