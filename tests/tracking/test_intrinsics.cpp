// The camera of a pyramid level (Intrinsics::level): centre sampling, which both pyramids
// implement (preprocessing.cl) and which the tracking on coarse levels relies on.
#include <array>
#include <utility>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "kinfu/intrinsics.hpp"

namespace kinfu {
namespace {

// A principal point away from the image centre and from multiples of 2^l, so that the convention
// of the coarse levels shows in cx and cy.
constexpr Intrinsics kCamera{525.f, 520.f, 318.6f, 243.7f, 640, 480};

// Direction (x / z, y / z) of the ray through pixel (u, v).
Eigen::Vector2d ray(const Intrinsics& intrinsics, double u, double v)
{
    return {(u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy};
}

TEST(Intrinsics, LevelScalesAllParametersBy2ToTheMinusL)
{
    const Intrinsics level2 = kCamera.level(2);
    EXPECT_FLOAT_EQ(level2.fx, 131.25f);
    EXPECT_FLOAT_EQ(level2.fy, 130.f);
    // Averaging 2 x 2 blocks per level would give (cx + 0.5) / 4 - 0.5 = 79.275 and 60.55.
    EXPECT_FLOAT_EQ(level2.cx, 79.65f);
    EXPECT_FLOAT_EQ(level2.cy, 60.925f);
    EXPECT_EQ(level2.width, 160);
    EXPECT_EQ(level2.height, 120);
}

// Pixel (u, v) of level l lies on the ray of pixel (2^l u, 2^l v) of level 0.
TEST(Intrinsics, LevelPixelsAreCentredOnLevel0Pixels)
{
    for (int l = 0; l < 4; ++l) {
        const Intrinsics level = kCamera.level(l);
        const double scale = 1 << l;
        const std::array<std::pair<double, double>, 3> pixels{
            {{0., 0.}, {7., 3.}, {level.width - 1., level.height - 1.}}};
        for (const auto& [u, v] : pixels)
            EXPECT_LT((ray(level, u, v) - ray(kCamera, scale * u, scale * v)).norm(), 1e-12)
                << "level " << l << ", pixel " << u << ", " << v;
    }
}

} // namespace
} // namespace kinfu
