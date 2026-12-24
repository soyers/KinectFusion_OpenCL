#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "kinfu/icp_settings.hpp"
#include "kinfu/intrinsics.hpp"
#include "kinfu/tracking_status.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"

namespace kinfu {

namespace detail {
struct IcpCommands;
}

struct IcpStatistics {
    std::array<int, kPyramidLevels> iterations{}; // performed per level
    // Of the last reduction, at the pose before the final update (on level 0 unless tracking failed
    // on a coarser level):
    std::int64_t inliers = 0;
    std::int64_t validPoints = 0;   // current points with valid vertex and normal
    double rmse = 0.;               // point-to-plane residual of the inliers [m]
    double minEigenvalueRatio = 0.; // smallest to largest eigenvalue of the scaled normal equations
    int constrainedDirections = 0;  // eigen-directions of the scaled normal equations that were updated
    bool converged = false;         // the last update on level 0 was below minUpdate (not required for Ok)
};

struct IcpResult {
    TrackingStatus status;
    // Motion of the current camera relative to the camera of the model prediction (maps current
    // camera coordinates to model camera coordinates). The initial guess unless status is Ok.
    Eigen::Isometry3d T_prev_camera;
    IcpStatistics statistics;
};

// Point-to-plane ICP with projective data association, coarse to fine over the pyramid levels.
// The device iterates on its own (kernels/icp.cl): every iteration evaluates the normal equations,
// solves them and updates the pose. The host enqueues all iterations of a frame at once and waits
// once, for the result; the iterations that remain when a level ends early return at once. Owns its
// kernels and buffers, allocated once for the image size, and keeps no other state: a result depends
// on the arguments of track only. Not thread-safe.
class Icp {
public:
    // Limits of the work-group size ICP_WG of the kernels, a compile-time constant of the program.
    static constexpr int kMinWorkGroupSize = 64;
    static constexpr int kMaxWorkGroupSize = 256;

    // Builds the program of the ICP (kernels/icp_layout.h and kernels/icp.cl) for device with
    // the largest power of two ICP_WG <= maxWorkGroupSize that the device runs: within its
    // work-group and work-item limits, with the reduction array
    // float[ICP_LAYOUT_SIZE][ICP_LOCAL_SUMS(ICP_WG)] in its local memory, and within the limit of
    // the compiled kernels (CL_KERNEL_WORK_GROUP_SIZE), which their register usage can lower: ICP_WG
    // is halved and the program rebuilt while a kernel does not support it. Throws
    // std::invalid_argument if maxWorkGroupSize < kMinWorkGroupSize and gpu::Error if no size of
    // at least kMinWorkGroupSize fits. extraOptions are appended to the build options
    // (e.g. -Werror).
    [[nodiscard]] static cl::Program buildProgram(const cl::Context& context, const cl::Device& device,
                                                  std::string_view extraOptions = {},
                                                  int maxWorkGroupSize = kMaxWorkGroupSize);

    // The work-group size ICP_WG of a program built by buildProgram.
    [[nodiscard]] static int workGroupSize(const cl::Program& program, const cl::Device& device);

    // The queue must be in order and the program built by buildProgram for its device. models: how many
    // models trackAll can track a frame against. Throws std::invalid_argument for invalid intrinsics,
    // settings or numbers of models or a program whose ICP_WG the device does not run, and gpu::Error for a
    // program without the kernels or if the device cannot allocate the buffers.
    Icp(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program, const Intrinsics& intrinsics,
        const IcpSettings& settings, int models = 1);
    // A copy would share the buffers
    Icp(const Icp&) = delete;
    Icp& operator=(const Icp&) = delete;
    Icp(Icp&&) = default;
    Icp& operator=(Icp&&) = default;
    ~Icp() = default;

    // Estimates T_prev_camera from the current-frame pyramid and the model pyramid, starting at
    // initialGuess. If events is given, the events of all enqueued commands are appended (for
    // profiling).
    //
    // initialGuess is the identity or a prediction of T_prev_camera. A constant-velocity model,
    // which predicts the T_prev_camera of the last frame, belongs to the caller, which knows what
    // happened to that frame: its motion predicts the current one only if it was tracked (status
    // Ok, pose not overridden) and the model has since been predicted from its pose. After a
    // failed frame, whose motion is unknown, or an overridden pose, the guess falls back to the
    // identity.
    [[nodiscard]] IcpResult track(const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                                  const Eigen::Isometry3d& initialGuess, std::vector<cl::Event>* events = nullptr);

    // The results of track for each of the first count images of the pyramid models, whose levels must all have
    // been computed (Preprocessing::computeModel with that number of images). The host waits once for all of
    // them, and the device works on them at the same time: an iteration for one of them occupies only a small
    // part of a GPU. Throws std::invalid_argument if count is not positive or larger than the number of models
    // of this ICP or of images of the pyramid.
    [[nodiscard]] std::vector<IcpResult> trackAll(const VertexNormalPyramid& current, const VertexNormalPyramid& models,
                                                  int count, const Eigen::Isometry3d& initialGuess,
                                                  std::vector<cl::Event>* events = nullptr);

private:
    // The commands of track (icp_program.hpp), which the tests of the kernels enqueue one by one
    friend struct detail::IcpCommands;

    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    IcpSettings settings_;
    cl::KernelFunctor<cl_float16, cl::Buffer> start_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl_uint, cl_uint, cl_float4, cl_float, cl_float,
                      cl_int, cl::Buffer, cl::Buffer>
        reduce_;
    cl::KernelFunctor<cl::Buffer, cl_uint, cl_int, cl_float, cl_float, cl_float, cl::Buffer> solve_;
    int workGroupSize_;
    int models_;
    cl::Buffer partialSums_; // of the work-groups of the last iteration, for each model
    cl::Buffer states_;      // an IcpState of kernels/icp_layout.h for each model
};

} // namespace kinfu
