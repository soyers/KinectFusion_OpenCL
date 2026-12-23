// Host tests of the comparison of a measured with a predicted depth image
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "depth_consistency.hpp"

namespace kinfu::test {
namespace {

constexpr float kNone = std::numeric_limits<float>::quiet_NaN();
constexpr int kWidth = 5;
constexpr int kHeight = 4;

std::vector<float> image(float depth)
{
    return std::vector<float>(static_cast<std::size_t>(kWidth * kHeight), depth);
}

} // namespace

TEST(DepthConsistency, CountsThePixelsWithBothDepths)
{
    std::vector<float> measured = image(1.f);
    std::vector<float> predicted = image(1.f);
    measured[0] = kNone;
    measured[1] = kNone;
    predicted[1] = kNone;
    predicted[7] = kNone;
    const DepthConsistency c = compareDepths(measured, predicted, kWidth, kHeight);
    EXPECT_EQ(c.measured, 18);
    EXPECT_EQ(c.predicted, 17);
    EXPECT_EQ(c.agreeing, 17);
    EXPECT_EQ(c.behind, 0);
}

// The tolerance is 2 cm and twice the noise coefficient of the sensor times the squared depth: 25.7 mm at
// 1 m and 71.3 mm at 3 m
TEST(DepthConsistency, ToleratesMoreAtLargerDepths)
{
    for (const auto& [z, tolerance] : {std::pair{1.f, 0.0257f}, std::pair{3.f, 0.0713f}}) {
        for (const float sign : {-1.f, 1.f}) {
            const DepthConsistency within =
                compareDepths(image(z), image(z + sign * 0.99f * tolerance), kWidth, kHeight);
            EXPECT_EQ(within.agreeing, 20) << z;
            EXPECT_EQ(within.behind, 0) << z;
            const DepthConsistency beyond =
                compareDepths(image(z), image(z + sign * 1.01f * tolerance), kWidth, kHeight);
            EXPECT_EQ(beyond.predicted, 20) << z;
            EXPECT_EQ(beyond.agreeing, 0) << z;
            // The measured point is behind the predicted one if that is closer to the camera
            EXPECT_EQ(beyond.behind, sign < 0.f ? 20 : 0) << z;
        }
    }
}

// An edge between surfaces at 1 m and 2 m that is one pixel off agrees, one that is two pixels off does not
TEST(DepthConsistency, ToleratesAnEdgeThatIsOnePixelOff)
{
    const auto edgeAt = [](int column) {
        std::vector<float> depth = image(1.f);
        for (int v = 0; v < kHeight; ++v)
            for (int u = column; u < kWidth; ++u)
                depth[static_cast<std::size_t>(v * kWidth + u)] = 2.f;
        return depth;
    };
    EXPECT_EQ(compareDepths(edgeAt(1), edgeAt(2), kWidth, kHeight).agreeing, 20);
    EXPECT_EQ(compareDepths(edgeAt(2), edgeAt(1), kWidth, kHeight).agreeing, 20);
    const DepthConsistency farther = compareDepths(edgeAt(1), edgeAt(3), kWidth, kHeight);
    EXPECT_EQ(farther.agreeing, 16);
    EXPECT_EQ(farther.behind, 4);
    const DepthConsistency nearer = compareDepths(edgeAt(3), edgeAt(1), kWidth, kHeight);
    EXPECT_EQ(nearer.agreeing, 16);
    EXPECT_EQ(nearer.behind, 0);
}

TEST(DepthConsistency, ComparesNothingWithoutDepths)
{
    for (const DepthConsistency& c : {compareDepths(image(kNone), image(1.f), kWidth, kHeight),
                                      compareDepths({}, {}, 0, 0)}) {
        EXPECT_EQ(c.measured, 0);
        EXPECT_EQ(c.predicted, 0);
        EXPECT_EQ(c.agreeing, 0);
    }
    EXPECT_EQ(compareDepths(image(1.f), image(kNone), kWidth, kHeight).measured, 20);
    EXPECT_EQ(compareDepths(image(1.f), image(kNone), kWidth, kHeight).predicted, 0);
}

TEST(DepthConsistency, RejectsImagesOfAnotherSize)
{
    EXPECT_THROW((void)compareDepths(image(1.f), image(1.f), kWidth, kHeight + 1), std::invalid_argument);
    EXPECT_THROW((void)compareDepths(image(1.f), std::vector<float>(19, 1.f), kWidth, kHeight), std::invalid_argument);
    EXPECT_THROW((void)compareDepths({}, {}, -1, 0), std::invalid_argument);
}

} // namespace kinfu::test
