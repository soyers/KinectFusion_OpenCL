#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "kinfu/icp_settings.hpp"
#include "kinfu/icp_solver.hpp"
#include "kinfu/intrinsics.hpp"
#include "kinfu/tracking_status.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"

namespace kinfu {

struct IcpStatistics {
    std::array<int, kPyramidLevels> iterations{}; // performed per level
    // Of the last reduction, at the pose before the final update (on level 0 unless tracking failed
    // on a coarser level):
    std::int64_t inliers = 0;
    std::int64_t validPoints = 0;   // current points with valid vertex and normal, see IcpSystem
    double rmse = 0.;               // point-to-plane residual of the inliers [m]
    double minEigenvalueRatio = 0.; // see IcpStep
    int constrainedDirections = 0;  // see IcpStep
    bool converged = false;         // level 0 ended early by the update criterion (not required for Ok)
};

struct IcpResult {
    TrackingStatus status;
    // Motion of the current camera relative to the camera of the model prediction (maps current
    // camera coordinates to model camera coordinates). The initial guess unless status is Ok.
    Eigen::Isometry3d T_prev_camera;
    IcpStatistics statistics;
};

// Point-to-plane ICP with projective data association, coarse to fine over the pyramid levels.
// Every iteration evaluates the normal equations on the device (kernels/icp.cl) and solves them on
// the host (IcpSolver). Owns its kernel and buffers, allocated once for the image size, and keeps
// no other state: a result depends on the arguments of track only. Not thread-safe.
class Icp {
public:
    // Limits of the reduction's work-group size ICP_WG, a compile-time constant of the program.
    static constexpr int kMinWorkGroupSize = 64;
    static constexpr int kMaxWorkGroupSize = 256;

    // Builds the program of the reduction (kernels/icp_layout.h and kernels/icp.cl) for device with
    // the largest power of two ICP_WG <= maxWorkGroupSize that the device runs: within its
    // work-group and work-item limits, with the reduction array
    // float[ICP_LAYOUT_SIZE][ICP_LOCAL_SUMS(ICP_WG)] in its local memory, and within the limit of
    // the compiled kernel (CL_KERNEL_WORK_GROUP_SIZE), which its register usage can lower: ICP_WG
    // is halved and the program rebuilt while the kernel does not support it. Throws
    // std::invalid_argument if maxWorkGroupSize < kMinWorkGroupSize and gpu::Error if no size of
    // at least kMinWorkGroupSize fits. extraOptions are appended to the build options
    // (e.g. -Werror).
    [[nodiscard]] static cl::Program buildProgram(const cl::Context& context, const cl::Device& device,
                                                  std::string_view extraOptions = {},
                                                  int maxWorkGroupSize = kMaxWorkGroupSize);

    // The work-group size ICP_WG of a program built by buildProgram.
    [[nodiscard]] static int workGroupSize(const cl::Program& program, const cl::Device& device);

    // program: built by buildProgram for the device of queue. Throws std::invalid_argument for
    // invalid intrinsics or settings or a reduction whose ICP_WG the device does not run (not built
    // by buildProgram), and gpu::Error for a program without the reduction or if the device cannot
    // allocate the buffers.
    Icp(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program, const Intrinsics& intrinsics,
        const IcpSettings& settings);
    // A copy would share the buffer of the partial sums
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
    // failed frame, whose pose and model prediction are held, or an overridden pose, the guess
    // falls back to the identity.
    [[nodiscard]] IcpResult track(const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                                  const Eigen::Isometry3d& initialGuess, std::vector<cl::Event>* events = nullptr);

    // Sums of the per-pixel contributions on level (0 to kPyramidLevels - 1) at the pose
    // T_prev_camera, added up in double. Deterministic: the work distribution depends on the
    // problem size only. Throws std::invalid_argument for another level.
    [[nodiscard]] IcpSums reduce(const VertexNormalPyramid& current, const VertexNormalPyramid& model, int level,
                                 const Eigen::Isometry3d& T_prev_camera, std::vector<cl::Event>* events = nullptr);

private:
    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    IcpSettings settings_;
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl::Buffer, cl::Buffer, cl_uint, cl_uint, cl_float16, cl_float4, cl_float,
                      cl_float, cl::Buffer>
        reduce_;
    int workGroupSize_;
    std::vector<float> hostPartialSums_;
    cl::Buffer partialSums_;
};

} // namespace kinfu
