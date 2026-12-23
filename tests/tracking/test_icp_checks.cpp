#include <gtest/gtest.h>

#include "icp_checks.hpp"
#include "point_scenes.hpp"

namespace kinfu::test {
namespace {

TEST(IcpChecks, RejectImplausibleMotionsAndInlierRatios)
{
    const IcpSolverSettings settings{};
    const double validPoints = 1000.;
    const double inliers = 100.;
    const Eigen::Vector3d axis(0.6, 0., 0.8);
    EXPECT_EQ(checkPlausibility(settings, motion(axis, 14.9, axis * 0.149), inliers, validPoints), TrackingStatus::Ok);
    EXPECT_EQ(checkPlausibility(settings, motion(axis, 0., axis * 0.151), inliers, validPoints),
              TrackingStatus::Implausible);
    EXPECT_EQ(checkPlausibility(settings, motion(axis, 15.1, Eigen::Vector3d::Zero()), inliers, validPoints),
              TrackingStatus::Implausible);
    EXPECT_EQ(checkPlausibility(settings, Eigen::Isometry3d::Identity(), 99., validPoints),
              TrackingStatus::Implausible);
}

} // namespace
} // namespace kinfu::test
