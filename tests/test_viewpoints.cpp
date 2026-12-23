// Host tests of the places that the relocalization starts from
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "pose_distance.hpp"
#include "viewpoints.hpp"

namespace kinfu::test {
namespace {

Eigen::Isometry3d pose(double x, double yawDeg = 0.)
{
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation().x() = x;
    T.linear() = Eigen::AngleAxisd(yawDeg * std::numbers::pi / 180., Eigen::Vector3d::UnitY()).toRotationMatrix();
    return T;
}

} // namespace

TEST(PoseDistance, ComparesTheMotionBetweenTwoPoses)
{
    EXPECT_NEAR(rotationDeg(pose(1., 30.)), 30., 1e-12);
    EXPECT_TRUE(isWithin(pose(1., 10.), pose(1.09, 14.), 0.1, 5.));
    EXPECT_FALSE(isWithin(pose(1., 10.), pose(1.11, 14.), 0.1, 5.));
    EXPECT_FALSE(isWithin(pose(1., 10.), pose(1.09, 16.), 0.1, 5.));
    EXPECT_FALSE(isWithin(pose(1., 10.), pose(1., -10.), 0.1, 5.));
}

TEST(Viewpoints, AddsAPoseOnlyIfItIsAwayFromTheOthers)
{
    Viewpoints viewpoints;
    viewpoints.add(pose(0.));
    viewpoints.add(pose(0.9 * Viewpoints::kSpacing, 0.9 * Viewpoints::kSpacingDeg));
    EXPECT_EQ(viewpoints.poses().size(), 1u);
    viewpoints.add(pose(1.1 * Viewpoints::kSpacing));
    viewpoints.add(pose(0., 1.1 * Viewpoints::kSpacingDeg));
    ASSERT_EQ(viewpoints.poses().size(), 3u);
    EXPECT_EQ(viewpoints.poses()[0].matrix(), pose(0.).matrix());
    EXPECT_EQ(viewpoints.poses()[1].matrix(), pose(1.1 * Viewpoints::kSpacing).matrix());
    EXPECT_EQ(viewpoints.poses()[2].matrix(), pose(0., 1.1 * Viewpoints::kSpacingDeg).matrix());
    // Back at the start
    viewpoints.add(pose(0.01));
    EXPECT_EQ(viewpoints.poses().size(), 3u);
}

// 1000 poses half a metre apart are far more than the capacity. Those that remain cover the whole path,
// from its start on, and no two are much closer to each other than an even distribution allows.
TEST(Viewpoints, CoversAPathOfAnyLengthWithABoundedNumberOfPoses)
{
    Viewpoints viewpoints;
    const int count = 1000;
    for (int i = 0; i < count; ++i) {
        viewpoints.add(pose(0.5 * i));
        ASSERT_LE(viewpoints.poses().size(), Viewpoints::kCapacity) << "after pose " << i;
    }
    const std::vector<Eigen::Isometry3d>& poses = viewpoints.poses();
    EXPECT_GE(poses.size(), Viewpoints::kCapacity / 3);
    EXPECT_EQ(poses.front().matrix(), pose(0.).matrix());
    const double even = 0.5 * count / static_cast<double>(Viewpoints::kCapacity);
    for (int i = 0; i < count; ++i) {
        const bool covered = std::ranges::any_of(
            poses, [&](const Eigen::Isometry3d& p) { return std::fabs(p.translation().x() - 0.5 * i) < 4. * even; });
        EXPECT_TRUE(covered) << "no viewpoint near pose " << i;
    }
    for (std::size_t i = 1; i < poses.size(); ++i)
        EXPECT_GT(poses[i].translation().x() - poses[i - 1].translation().x(), 0.5 * even);
}

TEST(Viewpoints, StartsAnewAfterClear)
{
    Viewpoints viewpoints;
    for (int i = 0; i < 1000; ++i)
        viewpoints.add(pose(0.5 * i));
    viewpoints.clear();
    EXPECT_TRUE(viewpoints.poses().empty());
    viewpoints.add(pose(0.));
    viewpoints.add(pose(1.1 * Viewpoints::kSpacing));
    EXPECT_EQ(viewpoints.poses().size(), 2u) << "the spacing is still that of the long path";
}

} // namespace kinfu::test
