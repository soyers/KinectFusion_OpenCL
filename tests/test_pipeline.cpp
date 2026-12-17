// Integration tests: fusion of several frames of an analytic scene and ICP pose estimation.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/imgproc/imgproc.hpp>

#include "cpu_icp.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "planar_image.hpp"
#include "synthetic_scene.hpp"
#include "test_common.hpp"

namespace kinfu::test {

using app::CpuIcp;
using app::interleave;

namespace
{
const float kNaN = std::numeric_limits<float>::quiet_NaN();

struct FusionFixture
{
    synthetic::Scene scene = synthetic::defaultScene();
    synthetic::Intrinsics intr = synthetic::Intrinsics::tum().scaled(4);
    Intrinsics intrinsics{intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height};
    int w = intr.width, h = intr.height;
    std::size_t pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    float volumeSize = 2.f;
    int volumeRes = 128;
    float trunc = 0.05f;

    InputFrame input = makeInputFrame(intrinsics, 5.f);
    SurfaceMeasurement measurement = makeSurfaceMeasurement(intrinsics, 0.3f);
    TsdfVolume volume = makeTsdfVolume({volumeRes, volumeSize, trunc, trunc, 64.f});
    Raycaster rc = makeRaycaster(intrinsics);

    float voxelSize() const { return volumeSize / volumeRes; }

    // Uploads a rendered frame as a sensor delivers it, 16-bit depth in units of 1 / 5000 m and
    // 8-bit colors, and computes its vertex and normal map
    void upload(const synthetic::Rendering& r)
    {
        cv::Mat depth = r.depth.clone();
        cv::patchNaNs(depth, 0.);
        cv::Mat rawDepth, bgr;
        depth.convertTo(rawDepth, CV_16U, 5000.);
        r.color.convertTo(bgr, CV_8U, 255.);
        input.upload({{rawDepth.ptr<std::uint16_t>(), pixels}, 5000.f, {bgr.ptr<std::uint8_t>(), 3 * pixels}, w, h});
        measurement.compute(input.depth());
    }

    void integrate(const Eigen::Matrix4f& pose)
    {
        upload(synthetic::render(scene, intr, pose));
        volume.integrate(input.depth(), input.colors(), intrinsics, Eigen::Isometry3d(pose.cast<double>()));
    }

    // True if the surface seen at pixel (u, v) lies well inside the volume
    bool insideVolume(const Eigen::Matrix4f& pose, int u, int v, float d) const
    {
        const Eigen::Vector3f pCam(d * (u - intr.cx) / intr.fx, d * (v - intr.cy) / intr.fy, d);
        const Eigen::Vector3f p = pose.topLeftCorner<3, 3>() * pCam + pose.topRightCorner<3, 1>();
        const float limit = volumeSize / 2 - 4 * voxelSize();
        return std::fabs(p.x()) < limit && std::fabs(p.y()) < limit && std::fabs(p.z()) < limit;
    }
};

struct Comparison
{
    float coverage;
    float medianError;
    float p95Error;
    float normalAgreement;
    float medianColorError;
};

// Raycasts the volume at pose and compares the result with the analytic rendering
Comparison compareWithGroundTruth(FusionFixture& f, const Eigen::Matrix4f& pose)
{
    const synthetic::Rendering truth = synthetic::render(f.scene, f.intr, pose);
    f.upload(truth);   // normal map of the ground truth depth for comparison
    const std::vector<float> tn = gpu::download<float>(testQueue(), f.measurement.normals());
    f.rc.raycast(f.volume, Eigen::Isometry3d(pose.cast<double>()));
    const std::vector<float> raycastDepth = gpu::download<float>(testQueue(), f.rc.depth());
    const std::vector<float> rn = gpu::download<float>(testQueue(), f.rc.normals());
    cv::Mat raycastColor(f.h, f.w, CV_32FC3);
    interleave(raycastColor, gpu::download<float>(testQueue(), f.rc.colors()).data());

    // Color edges are blurred by trilinear interpolation, so only compare pixels away from them
    cv::Mat gray, edges;
    cv::cvtColor(truth.color, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_8U, 255.0);
    cv::Canny(gray, edges, 10, 30);
    cv::dilate(edges, edges, cv::Mat(), cv::Point(-1, -1), 2);

    const size_t n = (size_t)f.w * f.h;
    std::vector<float> depthErrors, colorErrors;
    int expected = 0, normalsCompared = 0, normalsAgree = 0;
    for (int v = 0; v < (int)f.h; ++v)
    {
        for (int u = 0; u < (int)f.w; ++u)
        {
            const float d = truth.depth.at<float>(v, u);
            if (std::isnan(d) || !f.insideVolume(pose, u, v, d)) continue;
            ++expected;
            const size_t i = u + (size_t)f.w * v;
            const float r = raycastDepth[i];
            if (std::isnan(r)) continue;
            depthErrors.push_back(std::fabs(r - d));

            const float dot = rn[i] * tn[i] + rn[i + n] * tn[i + n] + rn[i + 2 * n] * tn[i + 2 * n];
            if (!std::isnan(dot))
            {
                ++normalsCompared;
                if (dot > 0.9f) ++normalsAgree;
            }

            if (!edges.at<uint8_t>(v, u))
            {
                const cv::Vec3f diff = raycastColor.at<cv::Vec3f>(v, u) - truth.color.at<cv::Vec3f>(v, u);
                colorErrors.push_back(std::max(std::fabs(diff[0]), std::max(std::fabs(diff[1]), std::fabs(diff[2]))));
            }
        }
    }
    Comparison c;
    c.coverage = expected > 0 ? (float)depthErrors.size() / expected : 0.f;
    c.medianError = percentile(depthErrors, 0.5f);
    c.p95Error = percentile(depthErrors, 0.95f);
    c.normalAgreement = normalsCompared > 0 ? (float)normalsAgree / normalsCompared : 0.f;
    c.medianColorError = percentile(colorErrors, 0.5f);
    return c;
}
}

TEST(Pipeline, FusedModelMatchesGroundTruthGeometry)
{
    FusionFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(6);
    for (const Eigen::Matrix4f& pose : poses)
        f.integrate(pose);

    // The last frame and a pose that was never observed exactly
    const Eigen::Matrix4f novel = synthetic::makePose(1.f, 0.5f, Eigen::Vector3f(0.015f, -0.01f, -1.0f));
    for (const Eigen::Matrix4f& pose : {poses.back(), novel})
    {
        const Comparison c = compareWithGroundTruth(f, pose);
        SCOPED_TRACE(::testing::Message() << "coverage " << c.coverage << ", median error " << c.medianError
                     << ", p95 error " << c.p95Error << ", normal agreement " << c.normalAgreement
                     << ", median color error " << c.medianColorError);
        EXPECT_GT(c.coverage, 0.97f);
        EXPECT_LT(c.medianError, 0.25f * f.voxelSize());
        EXPECT_LT(c.p95Error, 1.0f * f.voxelSize());
        EXPECT_GT(c.normalAgreement, 0.9f);
        EXPECT_LT(c.medianColorError, 0.02f);
    }
}

TEST(Pipeline, IcpRecoversSmallCameraMotion)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    const synthetic::Intrinsics intr = synthetic::Intrinsics::tum().scaled(2);
    const Eigen::Matrix4f prevPose = synthetic::trajectory(2)[0];
    const Eigen::Matrix4f motion = synthetic::makePose(1.f, -0.5f, Eigen::Vector3f(0.01f, -0.005f, 0.008f));
    const Eigen::Matrix4f nextPose = prevPose * motion;

    const synthetic::Rendering prev = synthetic::render(scene, intr, prevPose);
    const synthetic::Rendering next = synthetic::render(scene, intr, nextPose);
    cv::Mat nextGray;
    cv::cvtColor(next.color, nextGray, cv::COLOR_BGR2GRAY);

    const CpuIcp tracker({intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height}, 3.f);
    const std::optional<Eigen::Isometry3d> estimated = tracker.estimateMotion(prev.color, prev.depth, nextGray, next.depth);
    ASSERT_TRUE(estimated.has_value());

    const Eigen::Isometry3d expected(motion.cast<double>());
    const Eigen::Vector3d translationError = estimated->translation() - expected.translation();
    const Eigen::AngleAxisd rotationError(estimated->linear() * expected.linear().transpose());
    EXPECT_LT(translationError.norm(), 0.002) << "estimated\n" << estimated->matrix() << "\nexpected\n" << motion;
    EXPECT_LT(std::fabs(rotationError.angle()) * 180. / std::numbers::pi, 0.2);
}

TEST(Pipeline, IcpFailsWithoutValidDepth)
{
    const synthetic::Intrinsics intr = synthetic::Intrinsics::tum().scaled(4);
    const synthetic::Rendering prev = synthetic::render(synthetic::defaultScene(), intr, synthetic::trajectory(2)[0]);
    cv::Mat invalid(intr.height, intr.width, CV_32FC1, cv::Scalar(kNaN));
    cv::Mat gray(intr.height, intr.width, CV_32FC1, cv::Scalar(0.f));

    const CpuIcp tracker({intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height}, 3.f);
    EXPECT_FALSE(tracker.estimateMotion(prev.color, prev.depth, gray, invalid).has_value());
}

} // namespace kinfu::test
