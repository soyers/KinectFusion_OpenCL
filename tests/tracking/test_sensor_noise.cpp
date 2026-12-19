#include <cmath>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "synthetic_scene.hpp"

namespace {

// Fronto-parallel plane filling the image of a camera at the origin.
cv::Mat planeDepth(float z)
{
    const synthetic::Scene plane{{}, z, Eigen::Vector3f(0.5f, 0.5f, 0.5f)};
    return synthetic::render(plane, synthetic::Intrinsics::tum().scaled(2), Eigen::Matrix4f::Identity()).depth;
}

TEST(NormalSampler, HasZeroMeanAndUnitVariance)
{
    synthetic::NormalSampler normal(1);
    const int n = 200000;
    double sum = 0.;
    double squares = 0.;
    for (int i = 0; i < n; ++i) {
        const double x = normal();
        sum += x;
        squares += x * x;
    }
    EXPECT_NEAR(sum / n, 0., 0.01);
    EXPECT_NEAR(squares / n, 1., 0.01);
}

TEST(SensorNoise, IsDeterministic)
{
    const cv::Mat depth = planeDepth(1.2f);
    const cv::Mat a = synthetic::withSensorNoise(depth, 5);
    const cv::Mat b = synthetic::withSensorNoise(depth, 5);
    const cv::Mat c = synthetic::withSensorNoise(depth, 6);
    EXPECT_EQ(std::memcmp(a.data, b.data, a.total() * a.elemSize()), 0);
    EXPECT_NE(std::memcmp(a.data, c.data, a.total() * a.elemSize()), 0);
}

// Disparities lie on the 1/8 px grid and scatter by sqrt(0.065^2 + (1/8)^2 / 12) = 0.074 px
// (noise and quantization), i.e. the depth by 1.7 mm at 1 m and 15.4 mm at 3 m.
TEST(SensorNoise, FollowsTheDisparityModel)
{
    const double focalTimesBaseline = 43.5;
    const double disparitySigma = std::sqrt(0.065 * 0.065 + 0.125 * 0.125 / 12.);
    for (const float z : {1.f, 3.f}) {
        const cv::Mat noisy = synthetic::withSensorNoise(planeDepth(z), 11);
        double sum = 0.;
        double squares = 0.;
        int count = 0;
        for (auto it = noisy.begin<float>(); it != noisy.end<float>(); ++it) {
            ASSERT_FALSE(std::isnan(*it));
            const double steps = 8. * focalTimesBaseline / *it;
            EXPECT_NEAR(steps, std::round(steps), 1e-3);
            sum += *it - z;
            squares += (*it - z) * (*it - z);
            ++count;
        }
        const double expectedSigma = z * z / focalTimesBaseline * disparitySigma;
        const double mean = sum / count;
        EXPECT_LT(std::abs(mean), 0.1 * expectedSigma) << "z = " << z;
        EXPECT_NEAR(std::sqrt(squares / count - mean * mean), expectedSigma, 0.05 * expectedSigma) << "z = " << z;
    }
}

TEST(SensorNoise, DropsPixelsAtDepthEdges)
{
    const synthetic::Intrinsics intr = synthetic::Intrinsics::tum().scaled(2);
    const cv::Mat depth = synthetic::render(synthetic::defaultScene(), intr, synthetic::trajectory(2)[0]).depth;
    const cv::Mat noisy = synthetic::withSensorNoise(depth, 3);
    int dropped = 0;
    for (int v = 1; v < depth.rows - 1; ++v) {
        for (int u = 1; u < depth.cols - 1; ++u) {
            const float z = depth.at<float>(v, u);
            bool edge = false;
            for (const auto& [dv, du] : {std::pair{-1, 0}, std::pair{1, 0}, std::pair{0, -1}, std::pair{0, 1}})
                edge = edge || std::abs(depth.at<float>(v + dv, u + du) - z) > 0.05f;
            EXPECT_EQ(std::isnan(noisy.at<float>(v, u)), edge) << u << ", " << v;
            dropped += edge ? 1 : 0;
        }
    }
    // The silhouettes of both spheres
    EXPECT_GT(dropped, 500);
}

} // namespace
