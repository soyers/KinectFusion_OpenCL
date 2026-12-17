// Integration tests: fusion of several frames of an analytic scene and ICP pose estimation.
#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/imgproc/imgproc.hpp>

#include "cpu_icp.hpp"
#include "kinfu/cl_buffer.hpp"
#include "kinfu/kernel_executors.hpp"
#include "kinfu/kernel_matrices.hpp"
#include "kinfu/raycaster.hpp"
#include "kinfu/tsdf.hpp"
#include "planar_image.hpp"
#include "synthetic_scene.hpp"
#include "test_common.hpp"

namespace kinfu::test {

using app::CpuIcp;
using app::interleave;
using app::layer;

namespace
{
const float kNaN = std::numeric_limits<float>::quiet_NaN();

struct FusionFixture
{
    synthetic::Scene scene = synthetic::defaultScene();
    synthetic::Intrinsics intr = synthetic::Intrinsics::tum().scaled(4);
    Eigen::Matrix3f k = intr.matrix();
    cl_uint w = intr.width, h = intr.height;
    float volumeSize = 2.f;
    cl_uint volumeRes = 128;
    float trunc = 0.05f;

    clBuffer<cl_float> depth{sharedFrame(), (size_t)w * h};
    clBuffer<cl_float> color{sharedFrame(), (size_t)w * h * 3};
    clBuffer<cl_float> vertices{sharedFrame(), (size_t)w * h * 3};
    clBuffer<cl_float> normals{sharedFrame(), (size_t)w * h * 3};
    tsdf volume{sharedFrame(), volumeRes, volumeSize};
    raycaster rc{sharedFrame(), w, h, k};

    float voxelSize() const { return volumeSize / volumeRes; }

    // Uploads a rendered frame and computes its vertex and normal map
    void upload(const synthetic::Rendering& r)
    {
        layer(depth.hostBuffer(), r.depth);
        depth.upload();
        layer(color.hostBuffer(), r.color);
        color.upload();
        calculateVertexMap(sharedFrame(), vertices.deviceBuffer(), depth.deviceBuffer(), convertEigen(Eigen::Matrix3f(k.inverse())), 5.f, w, h);
        calculateNormalMap(sharedFrame(), normals.deviceBuffer(), vertices.deviceBuffer(), 0.3f, w, h);
    }

    void integrate(const Eigen::Matrix4f& pose)
    {
        upload(synthetic::render(scene, intr, pose));
        volume.integrate(depth.deviceBuffer(), color.deviceBuffer(), k, Eigen::Matrix4f(pose.inverse()), trunc, trunc, 64.f, w, h, volumeRes, volumeSize);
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
    f.normals.download();
    f.rc.raycastVolume(f.volume, pose);
    f.rc.depthMapBuffer().download();
    f.rc.normalMapBuffer().download();
    f.rc.colorMapBuffer().download();
    cv::Mat raycastColor(f.h, f.w, CV_32FC3);
    interleave(raycastColor, f.rc.colorMapBuffer().hostBuffer());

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
            const float r = f.rc.depthMapBuffer().hostBuffer()[i];
            if (std::isnan(r)) continue;
            depthErrors.push_back(std::fabs(r - d));

            const float* rn = f.rc.normalMapBuffer().hostBuffer();
            const float* tn = f.normals.hostBuffer();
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

    CpuIcp tracker(3.f, intr.matrix());
    ASSERT_TRUE(tracker.calculateTransform(prev.color, prev.depth, nextGray, next.depth));

    const Eigen::Matrix4f estimated = tracker.getCurrPos();
    const Eigen::Vector3f translationError = estimated.topRightCorner<3, 1>() - motion.topRightCorner<3, 1>();
    const Eigen::AngleAxisf rotationError(Eigen::Matrix3f(estimated.topLeftCorner<3, 3>() * motion.topLeftCorner<3, 3>().transpose()));
    EXPECT_LT(translationError.norm(), 0.002f) << "estimated\n" << estimated << "\nexpected\n" << motion;
    EXPECT_LT(std::fabs(rotationError.angle()) * 180.f / 3.14159265f, 0.2f);
}

TEST(Pipeline, IcpFailureKeepsPose)
{
    const synthetic::Intrinsics intr = synthetic::Intrinsics::tum().scaled(4);
    const synthetic::Rendering prev = synthetic::render(synthetic::defaultScene(), intr, synthetic::trajectory(2)[0]);
    cv::Mat invalid(intr.height, intr.width, CV_32FC1, cv::Scalar(kNaN));
    cv::Mat gray(intr.height, intr.width, CV_32FC1, cv::Scalar(0.f));

    CpuIcp tracker(3.f, intr.matrix());
    EXPECT_FALSE(tracker.calculateTransform(prev.color, prev.depth, gray, invalid));
    EXPECT_TRUE(tracker.getCurrPos().isApprox(Eigen::Matrix4f::Identity()));
}

} // namespace kinfu::test
