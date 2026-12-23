#pragma once

// What the tests of the pipeline share: the frames that a sensor delivers of the analytic scene, and the
// comparison of poses, results and states of pipelines

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/pipeline.hpp"
#include "synthetic_scene.hpp"
#include "test_common.hpp"

namespace kinfu::test {

inline constexpr float kDepthScale = 5000.f;

inline Intrinsics intrinsicsOf(const synthetic::Intrinsics& camera)
{
    return {camera.fx, camera.fy, camera.cx, camera.cy, camera.width, camera.height};
}

inline Eigen::Isometry3d isometry(const Eigen::Matrix4f& pose)
{
    return Eigen::Isometry3d(pose.cast<double>());
}

// A frame as a sensor delivers it, 16-bit depth in units of 1 / depthScale m and 8-bit colors
struct SensorFrame {
    cv::Mat depth; // CV_16UC1
    cv::Mat bgr;   // CV_8UC3, empty without colors
    float depthScale = kDepthScale;

    [[nodiscard]] DepthFrameView view() const
    {
        const std::span<const std::uint16_t> rawDepth(depth.ptr<std::uint16_t>(), depth.total());
        std::span<const std::uint8_t> colors;
        if (!bgr.empty())
            colors = {bgr.ptr<std::uint8_t>(), 3 * bgr.total()};
        return {rawDepth, depthScale, colors, depth.cols, depth.rows};
    }
};

inline SensorFrame sensorFrame(const synthetic::Rendering& rendering)
{
    cv::Mat depth = rendering.depth.clone();
    cv::patchNaNs(depth, 0.);
    SensorFrame frame;
    depth.convertTo(frame.depth, CV_16U, kDepthScale);
    rendering.color.convertTo(frame.bgr, CV_8U, 255.);
    return frame;
}

// The scene of synthetic_scene.hpp, seen by a downscaled Kinect, and a volume around it
struct SceneFixture {
    synthetic::Scene scene = synthetic::defaultScene();
    synthetic::Intrinsics camera = synthetic::Intrinsics::tum().scaled(4);
    Intrinsics intrinsics = intrinsicsOf(camera);
    Settings settings{.volume = {128, 2.f, 0.05f, 0.05f, 64.f}, .depthRange = {.max = 5.f}};

    [[nodiscard]] float voxelSize() const
    {
        return settings.volume.size / static_cast<float>(settings.volume.resolution);
    }

    [[nodiscard]] SensorFrame frame(const Eigen::Matrix4f& T_volume_camera) const
    {
        return sensorFrame(synthetic::render(scene, camera, T_volume_camera));
    }

    // True if the surface seen at pixel (u, v) at depth d lies well inside the volume
    [[nodiscard]] bool insideVolume(const Eigen::Matrix4f& T_volume_camera, int u, int v, float d) const
    {
        const Eigen::Vector3f pCam(d * (static_cast<float>(u) - camera.cx) / camera.fx,
                                   d * (static_cast<float>(v) - camera.cy) / camera.fy, d);
        const Eigen::Vector3f p = T_volume_camera.topLeftCorner<3, 3>() * pCam + T_volume_camera.topRightCorner<3, 1>();
        const float limit = settings.volume.size / 2 - 4 * voxelSize();
        return std::fabs(p.x()) < limit && std::fabs(p.y()) < limit && std::fabs(p.z()) < limit;
    }
};

// Floats that are equal or both NaN
inline bool sameValues(const std::vector<float>& a, const std::vector<float>& b)
{
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](float x, float y) { return x == y || (std::isnan(x) && std::isnan(y)); });
}

// The errors of an estimated camera pose
struct PoseError {
    double position;    // [m]
    double rotationDeg; // angle of the rotation between estimate and truth
};

inline PoseError poseError(const Eigen::Isometry3d& estimate, const Eigen::Matrix4f& truth)
{
    const Eigen::Isometry3d t = isometry(truth);
    return {(estimate.translation() - t.translation()).norm(),
            Eigen::AngleAxisd(t.linear().transpose() * estimate.linear()).angle() * 180. / std::numbers::pi};
}

// A frame with the depth noise of the sensor model, deterministic for a given seed
inline SensorFrame noisyFrame(const SceneFixture& f, const Eigen::Matrix4f& T_volume_camera, std::uint32_t seed)
{
    synthetic::Rendering rendering = synthetic::render(f.scene, f.camera, T_volume_camera);
    rendering.depth = synthetic::withSensorNoise(rendering.depth, seed);
    return sensorFrame(rendering);
}

// A frame without any valid depth
inline SensorFrame emptyFrame(const SceneFixture& f)
{
    return {cv::Mat(f.camera.height, f.camera.width, CV_16UC1, cv::Scalar(0)), cv::Mat()};
}

// The volume and the model prediction of a pipeline
inline std::vector<std::vector<float>> stateOf(const Pipeline& pipeline)
{
    const TsdfVolume& volume = pipeline.volume();
    const SurfaceMaps model = pipeline.model();
    std::vector<std::vector<float>> state;
    for (const cl::Buffer& buffer :
         {volume.values(), volume.weights(), volume.colors(), model.depth, model.vertices, model.normals, model.colors})
        state.push_back(gpu::download<float>(testQueue(), buffer));
    return state;
}

// Whether two trackings had the same outcome, to the last bit
inline bool sameStatistics(const IcpStatistics& a, const IcpStatistics& b)
{
    return a.iterations == b.iterations && a.inliers == b.inliers && a.validPoints == b.validPoints &&
           a.rmse == b.rmse && a.minEigenvalueRatio == b.minEigenvalueRatio &&
           a.constrainedDirections == b.constrainedDirections && a.converged == b.converged;
}

// Whether two pipelines processed a frame alike, to the last bit: the pipelines are deterministic,
// so the tracking of the same frame against the same model differs only by its initial guess
inline bool sameResult(const FrameResult& a, const FrameResult& b)
{
    return a.T_volume_camera.matrix() == b.T_volume_camera.matrix() && a.fused == b.fused &&
           a.relocalized == b.relocalized && a.status == b.status &&
           a.icp.has_value() == b.icp.has_value() && (!a.icp || sameStatistics(*a.icp, *b.icp));
}

} // namespace kinfu::test
