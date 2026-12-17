#include "kinfu/input_frame.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "camera.hpp"
#include "embedded_kernels.hpp"
#include "gpu/launch.hpp"
#include "gpu/program.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"

namespace kinfu {
namespace {

const DepthRange& validated(const DepthRange& depthRange)
{
    if (!(depthRange.min >= 0.f) || !(depthRange.max > depthRange.min) || !std::isfinite(depthRange.max))
        throw std::invalid_argument("InputFrame: the depth range must satisfy 0 <= min < max, max finite");
    return depthRange;
}

} // namespace

cl::Program InputFrame::buildProgram(const cl::Context& context, const cl::Device& device,
                                     std::string_view extraOptions)
{
    return gpu::buildProgram(context, device, "the input frame", {kernels::common_cl, kernels::input_frame_cl},
                             extraOptions);
}

InputFrame::InputFrame(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
                       const Intrinsics& intrinsics, const DepthRange& depthRange)
try : queue_(std::move(queue)),
      intrinsics_(validated(intrinsics)),
      depthRange_(validated(depthRange)),
      depthFromRaw_(program, "depth_from_raw"),
      colorsFromBgr_(program, "colors_from_bgr"),
      rawDepth_(gpu::createBuffer(context, CL_MEM_READ_ONLY, sizeof(std::uint16_t) * pixelCount(intrinsics),
                                  "the raw depth image")),
      bgr_(gpu::createBuffer(context, CL_MEM_READ_ONLY, 3 * pixelCount(intrinsics), "the raw color image")),
      depth_(gpu::createBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * pixelCount(intrinsics), "the depth image")),
      colors_(gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * sizeof(float) * pixelCount(intrinsics),
                                "the color image")) {
    const auto device = queue_.getInfo<CL_QUEUE_DEVICE>();
    gpu::checkWorkGroup(depthFromRaw_.getKernel(), device);
    gpu::checkWorkGroup(colorsFromBgr_.getKernel(), device);
} catch (const cl::Error& error) {
    gpu::rethrow("setting up the input frame", error);
}

void InputFrame::upload(const DepthFrameView& frame)
{
    if (frame.width != intrinsics_.width || frame.height != intrinsics_.height)
        throw std::invalid_argument("InputFrame: the frame has " + std::to_string(frame.width) + " x " +
                                    std::to_string(frame.height) + " pixels instead of " +
                                    std::to_string(intrinsics_.width) + " x " + std::to_string(intrinsics_.height));
    const std::size_t pixels = pixelCount(intrinsics_);
    if (frame.depth.size() != pixels || (!frame.bgr.empty() && frame.bgr.size() != 3 * pixels))
        throw std::invalid_argument("InputFrame: the images do not have the size of the frame");
    if (!(frame.depthScale > 0.f && std::isfinite(frame.depthScale)))
        throw std::invalid_argument("InputFrame: the depth scale must be positive and finite");
    gpu::upload(queue_, rawDepth_, frame.depth);
    if (!frame.bgr.empty())
        gpu::upload(queue_, bgr_, frame.bgr);

    const auto width = static_cast<cl_uint>(intrinsics_.width);
    const auto height = static_cast<cl_uint>(intrinsics_.height);
    try {
        depthFromRaw_(gpu::overGrid(queue_, intrinsics_.width, intrinsics_.height), rawDepth_, depth_,
                      1.f / frame.depthScale, depthRange_.min, depthRange_.max, width, height);
        if (frame.bgr.empty())
            queue_.enqueueFillBuffer(colors_, 0.f, 0, 3 * sizeof(float) * pixels);
        else
            colorsFromBgr_(gpu::overGrid(queue_, intrinsics_.width, intrinsics_.height), bgr_, colors_, width,
                           height);
    } catch (const cl::Error& error) {
        gpu::rethrow("converting the input frame", error);
    }
}

} // namespace kinfu
