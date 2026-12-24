// Host tests of the measure how well a surface determines the pose of the camera
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "normal_sampler.hpp"
#include "visible_motion.hpp"

namespace kinfu::test {
namespace {

constexpr int kSide = 40; // pixels
constexpr std::size_t kPixels = std::size_t{kSide} * kSide;

struct Point {
    Eigen::Vector3f position;
    Eigen::Vector3f normal;
};

// The point of a surface at the coordinates of a pixel, in [-1, 1)
using Surface = std::function<Point(float, float)>;

struct Maps {
    std::vector<float> vertices = std::vector<float>(3 * kPixels);
    std::vector<float> normals = std::vector<float>(3 * kPixels);
};

// The maps of a surface, with noise of that standard deviation in each component of the normals
Maps mapsOf(const Surface& surface, float sigma = 0.f, std::uint32_t seed = 1)
{
    synthetic::NormalSampler noise(seed);
    Maps maps;
    for (std::size_t i = 0; i < kPixels; ++i) {
        Point p = surface(static_cast<float>(i % kSide) / (kSide / 2) - 1.f,
                          static_cast<float>(i / kSide) / (kSide / 2) - 1.f);
        for (float& component : p.normal)
            component += sigma * static_cast<float>(noise());
        p.normal.normalize();
        for (int c = 0; c < 3; ++c) {
            maps.vertices[static_cast<std::size_t>(c) * kPixels + i] = p.position[c];
            maps.normals[static_cast<std::size_t>(c) * kPixels + i] = p.normal[c];
        }
    }
    return maps;
}

double leastVisibleMotion(const Maps& measured, const Maps& model)
{
    return kinfu::leastVisibleMotion(measured.vertices, measured.normals, model.vertices, model.normals);
}

// The same surface measured and predicted, with independent noise
double leastVisibleMotion(const Surface& surface, float sigma)
{
    return leastVisibleMotion(mapsOf(surface, sigma, 1), mapsOf(surface, sigma, 2));
}

Point plane(float x, float y)
{
    return {{0.5f * x, 0.4f * y, 1.f}, {0.f, 0.f, 1.f}};
}

// A wall and a floor, which meet in the middle of the image
Point edge(float x, float y)
{
    if (y < 0.f)
        return plane(x, y);
    return {{0.5f * x, 0.f, 1.f - 0.4f * y}, {0.f, 1.f, 0.f}};
}

// Three sides of a cube that meet in the middle of the image, at a distance and with a size
Surface corner(float distance, float size)
{
    return [=](float x, float y) -> Point {
        const Eigen::Vector3f tip(0.f, 0.f, distance);
        if (y < 0.f)
            return {tip + size * Eigen::Vector3f(x, 0.f, -y), {0.f, 1.f, 0.f}};
        if (x < 0.f)
            return {tip + size * Eigen::Vector3f(0.f, y, -x), {1.f, 0.f, 0.f}};
        return {tip + size * Eigen::Vector3f(x, y, 0.f), {0.f, 0.f, 1.f}};
    };
}

} // namespace

// A plane slides along itself and an edge along its line, also if noise makes them look curved, because it is
// another noise in each of the two maps
TEST(VisibleMotion, IsAboutZeroIfTheSurfaceCanSlide)
{
    for (const Surface& surface : {Surface(plane), Surface(edge)}) {
        EXPECT_NEAR(leastVisibleMotion(surface, 0.f), 0., 1e-9);
        for (const float sigma : {0.03f, 0.1f})
            EXPECT_LT(std::fabs(leastVisibleMotion(surface, sigma)), 1e-3) << "sigma " << sigma;
        const Maps noisy = mapsOf(surface, 0.1f);
        EXPECT_GT(leastVisibleMotion(noisy, noisy), 5e-3);
    }
}

// Normals that are 25 degrees off the one of a plane, in directions that depend on the column in one map and on the
// row in the other one, so they are independent. To leave out the pixels where they differ most would make the plane
// look curved.
TEST(VisibleMotion, IsZeroForAPlaneWithMuchNoise)
{
    // Signs whose sums with 1, k and k^2 are 0 over 8 pixels, a Thue-Morse sequence, so the noise averages out exactly
    const auto sign = [](int k) { return std::popcount(static_cast<unsigned>(k % 8)) % 2 == 0 ? 1.f : -1.f; };
    const auto noisyPlane = [&](bool alongRows) {
        return mapsOf([&, alongRows](float x, float y) -> Point {
            const int k = static_cast<int>(std::lround(((alongRows ? x : y) + 1.f) * (kSide / 2)));
            const Eigen::Vector3f normal(0.3f * sign(k), 0.3f * sign(k) * sign(k / 8), std::sqrt(0.82f));
            return {plane(x, y).position, normal};
        });
    };
    EXPECT_NEAR(leastVisibleMotion(noisyPlane(true), noisyPlane(false)), 0., 1e-6);
}

TEST(VisibleMotion, IsThatOfTheShapeWithNoise)
{
    const double exact = leastVisibleMotion(corner(1.f, 0.1f), 0.f);
    EXPECT_GT(exact, 0.05);
    EXPECT_NEAR(leastVisibleMotion(corner(1.f, 0.1f), 0.1f), exact, 0.1 * exact);
}

TEST(VisibleMotion, IsTheSameForASurfaceOfAnotherSizeAndDistance)
{
    const double value = leastVisibleMotion(corner(1.f, 0.1f), 0.f);
    for (const float distance : {0.5f, 3.f}) {
        for (const float size : {0.05f, 1.f})
            EXPECT_NEAR(leastVisibleMotion(corner(distance, size), 0.f), value, 1e-3 * value)
                << distance << ' ' << size;
    }
}

// Pixels without a surface in one of the maps or with different ones do not count
TEST(VisibleMotion, ComparesOnlyWhatBothMapsShow)
{
    const Maps measured = mapsOf(corner(1.f, 0.1f));
    Maps model = measured;
    for (float& x : model.vertices)
        x += 0.1f;
    EXPECT_EQ(leastVisibleMotion(measured, model), 0.);
    // Only the part x >= 0, y >= 0 is left, which is a plane
    model = mapsOf([](float x, float y) -> Point {
        if (x >= 0.f && y >= 0.f)
            return corner(1.f, 0.1f)(x, y);
        const Eigen::Vector3f none = Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN());
        return {none, none};
    });
    EXPECT_NEAR(leastVisibleMotion(measured, model), 0., 1e-9);
    // Some pixels without normals
    model = measured;
    for (std::size_t i = 0; i < model.normals.size(); i += 7)
        model.normals[i] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_GT(leastVisibleMotion(measured, model), 0.05);
    // Too few pixels, 7 x 7 around the tip of the corner
    model = mapsOf([](float x, float y) -> Point {
        Point point = corner(1.f, 0.1f)(x, y);
        if (std::max(std::abs(x), std::abs(y)) > 3.5f / (kSide / 2))
            point.position.setConstant(std::numeric_limits<float>::quiet_NaN());
        return point;
    });
    EXPECT_EQ(leastVisibleMotion(measured, model), 0.);
    EXPECT_EQ(kinfu::leastVisibleMotion({}, {}, {}, {}), 0.);
}

TEST(VisibleMotion, RejectsMapsOfDifferentSizes)
{
    const std::vector<float> map(12, 1.f);
    const std::vector<float> smaller(9, 1.f);
    const std::vector<float> uneven(11, 1.f);
    EXPECT_THROW((void)kinfu::leastVisibleMotion(smaller, map, map, map), std::invalid_argument);
    EXPECT_THROW((void)kinfu::leastVisibleMotion(map, smaller, map, map), std::invalid_argument);
    EXPECT_THROW((void)kinfu::leastVisibleMotion(map, map, smaller, map), std::invalid_argument);
    EXPECT_THROW((void)kinfu::leastVisibleMotion(map, map, map, smaller), std::invalid_argument);
    EXPECT_THROW((void)kinfu::leastVisibleMotion(uneven, uneven, uneven, uneven), std::invalid_argument);
}

} // namespace kinfu::test
