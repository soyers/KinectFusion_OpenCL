// Host tests of the comparison of the colors of a frame with those of the model
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "color_consistency.hpp"

namespace kinfu::test {
namespace {

constexpr float kNone = std::numeric_limits<float>::quiet_NaN();
constexpr int kLevel = 1;
constexpr Intrinsics kFrame{260.f, 260.f, 160.f, 120.f, 320, 240};
constexpr int kWidth = kFrame.width >> kLevel;
constexpr int kHeight = kFrame.height >> kLevel;
constexpr std::size_t kPixels = std::size_t{kWidth} * kHeight;
const std::vector<float> kDepth(kPixels, 1.5f);

// A picture of squares of 3 x 3 cells, 12 x 12 pixels of the level, in random colors between 0.2 and 0.8
class Picture {
public:
    explicit Picture(unsigned seed)
    {
        std::mt19937 random(seed);
        for (float& value : values_)
            value = 0.2f + 0.6f * static_cast<float>(random() % 1000) / 999.f;
    }

    // Channel 0 (red) to 2 of the pixel (u, v) of the level, which can be outside of the image
    [[nodiscard]] float at(int u, int v, int channel) const
    {
        return values_[static_cast<std::size_t>(((v + 24) / 12 * 20 + (u + 24) / 12) * 3 + channel)];
    }

private:
    std::vector<float> values_ = std::vector<float>(20 * 16 * 3);
};

// What the camera delivers of the picture moved by (du, dv) pixels of the level, seen through light(color, u, channel)
template <typename Light>
std::vector<std::uint8_t> frameOf(const Picture& picture, int du, int dv, Light light)
{
    std::vector<std::uint8_t> bgr;
    for (int v = 0; v < kFrame.height; ++v)
        for (int u = 0; u < kFrame.width; ++u)
            for (const int channel : {2, 1, 0})
                bgr.push_back(static_cast<std::uint8_t>(
                    255.f * light(picture.at((u >> kLevel) - du, (v >> kLevel) - dv, channel), u, channel)));
    return bgr;
}

std::vector<std::uint8_t> frameOf(const Picture& picture, int du = 0, int dv = 0)
{
    return frameOf(picture, du, dv, [](float color, int, int) { return color; });
}

// The planar colors that the model predicts
std::vector<float> modelOf(const Picture& picture)
{
    std::vector<float> colors;
    for (int channel = 0; channel < 3; ++channel)
        for (int v = 0; v < kHeight; ++v)
            for (int u = 0; u < kWidth; ++u)
                colors.push_back(picture.at(u, v, channel));
    return colors;
}

std::optional<double> correlation(const std::vector<std::uint8_t>& bgr, const std::vector<float>& colors,
                                  const std::vector<float>& measured = kDepth,
                                  const std::vector<float>& predicted = kDepth,
                                  Surroundings surroundings = Surroundings::All)
{
    return correlateColors(bgr, kFrame, kLevel, measured, predicted, colors, surroundings);
}

} // namespace

TEST(ColorConsistency, TellsAPictureFromOthers)
{
    const std::vector<float> model = modelOf(Picture(1));
    EXPECT_GT(correlation(frameOf(Picture(1)), model).value(), 0.95);
    for (unsigned seed = 2; seed < 12; ++seed)
        EXPECT_LT(correlation(frameOf(Picture(seed)), model).value(), 0.3) << seed;
}

// A shorter exposure, another white balance and light that falls off to one side
TEST(ColorConsistency, DoesNotDependOnTheLight)
{
    const auto light = [](float color, int u, int channel) {
        return color * (0.7f - 0.1f * static_cast<float>(channel)) *
               (1.f - 0.5f * static_cast<float>(u) / static_cast<float>(kFrame.width));
    };
    EXPECT_GT(correlation(frameOf(Picture(1), 0, 0, light), modelOf(Picture(1))).value(), 0.9);
}

// The two cameras do not take their images at the same time
TEST(ColorConsistency, FindsAShiftOfUpToOneCell)
{
    const std::vector<float> model = modelOf(Picture(1));
    EXPECT_GT(correlation(frameOf(Picture(1), 4, -4), model).value(), 0.95);
    EXPECT_GT(correlation(frameOf(Picture(1), -4, 0), model).value(), 0.95);
    EXPECT_LT(correlation(frameOf(Picture(1), 14, 0), model).value(), 0.3);
}

// The upper half of the frame shows something else, which does not count where its depth does not agree, where the
// model shows no surface or where the frame has no depth
TEST(ColorConsistency, ComparesOnlyWhereTheDepthsAgree)
{
    const std::vector<float> model = modelOf(Picture(1));
    std::vector<std::uint8_t> frame = frameOf(Picture(1));
    const std::vector<std::uint8_t> other = frameOf(Picture(2));
    std::copy_n(other.begin(), other.size() / 2, frame.begin());
    const double everywhere = correlation(frame, model).value();
    EXPECT_LT(everywhere, 0.7);
    for (const float upper : {1.f, 2.f, kNone}) {
        std::vector<float> depth = kDepth;
        std::fill_n(depth.begin(), kPixels / 2, upper);
        EXPECT_GT(correlation(frame, model, depth).value(), 0.9) << upper;
        EXPECT_GT(correlation(frame, model, kDepth, depth).value(), 0.9) << upper;
    }
}

// White bars in front of a dull picture, which the color camera sees where the depth camera does or one cell beside it.
// The mean of all surroundings contains them, that of the compared ones does not.
TEST(ColorConsistency, LeavesTheCellsThatAreNotComparedOutOfTheSurroundings)
{
    const auto isBar = [](int u) { return u % 40 < 20; }; // pixels of the level
    std::vector<float> measured = kDepth;
    for (std::size_t i = 0; i < measured.size(); ++i) {
        if (isBar(static_cast<int>(i % kWidth)))
            measured[i] = 0.5f;
    }
    const auto compare = [&](unsigned seed, int du, Surroundings surroundings) {
        const auto seenPastBars = [&](float color, int u, int) {
            return isBar((u >> kLevel) - du + 40) ? 1.f : 0.3f * color;
        };
        return correlation(frameOf(Picture(seed), du, 0, seenPastBars), modelOf(Picture(1)), measured, kDepth,
                           surroundings)
            .value();
    };
    for (const int du : {-4, 0, 4}) {
        SCOPED_TRACE(du);
        EXPECT_LT(compare(1, du, Surroundings::All), 0.38);
        EXPECT_GT(compare(1, du, Surroundings::Compared), 0.95);
        for (unsigned seed = 2; seed < 12; ++seed)
            EXPECT_LT(compare(seed, du, Surroundings::Compared), 0.38) << seed;
    }
}

TEST(ColorConsistency, SaysNothingWithoutContrast)
{
    const auto wall = [](float color, int, int) { return 0.7f + 0.05f * color; };
    const std::vector<float> model = modelOf(Picture(1));
    const std::vector<std::uint8_t> frame = frameOf(Picture(1));
    EXPECT_FALSE(correlation(frameOf(Picture(1), 0, 0, wall), model));
    EXPECT_FALSE(correlation(frame, std::vector<float>(3 * kPixels, 0.7f)));
    // A frame and a model without colors, and nothing to compare
    EXPECT_FALSE(correlation({}, model));
    EXPECT_FALSE(correlation(frame, std::vector<float>(3 * kPixels, 0.f)));
    EXPECT_FALSE(correlation(frame, model, std::vector<float>(kPixels, kNone)));
}

// Black parts of the model are surfaces that only frames without colors have seen
TEST(ColorConsistency, LeavesOutPartsOfTheModelWithoutColors)
{
    const auto partlyBlack = [](std::vector<float> colors) {
        for (std::size_t i = 0; i < colors.size(); ++i) {
            if (i % kWidth < 2 * kWidth / 3)
                colors[i] = 0.f;
        }
        return colors;
    };
    EXPECT_GT(correlation(frameOf(Picture(1)), partlyBlack(modelOf(Picture(1)))).value(), 0.9);
    EXPECT_LT(correlation(frameOf(Picture(2)), partlyBlack(modelOf(Picture(1)))).value(), 0.38);
}

// The contrast of the compared cells depends on the shift. Near the limit it must not leave out the right one.
TEST(ColorConsistency, SaysNothingOrTheTruthInTheDark)
{
    const std::vector<float> model = modelOf(Picture(1));
    int answers = 0;
    int abstentions = 0;
    struct Shift {
        int du;
        int dv;
    };
    for (const Shift& shift : {Shift{0, 0}, Shift{4, -4}, Shift{-4, 0}, Shift{0, 4}, Shift{4, 4}}) {
        for (float exposure = 0.15f; exposure < 0.35f; exposure += 0.005f) {
            const auto light = [&](float color, int, int) { return exposure * color; };
            const auto result = correlation(frameOf(Picture(1), shift.du, shift.dv, light), model);
            if (result) {
                EXPECT_GT(*result, 0.9) << exposure << ", moved by " << shift.du << ", " << shift.dv;
            }
            ++(result ? answers : abstentions);
        }
    }
    EXPECT_GT(answers, 0);
    EXPECT_GT(abstentions, 0);
}

TEST(ColorConsistency, RejectsImagesOfAnotherSize)
{
    const std::vector<std::uint8_t> frame = frameOf(Picture(1));
    const std::vector<float> model = modelOf(Picture(1));
    const std::vector<float> small(kPixels - 1, 1.5f);
    EXPECT_THROW((void)correlation(std::vector<std::uint8_t>(3 * kPixels), model), std::invalid_argument);
    EXPECT_THROW((void)correlation(frame, kDepth), std::invalid_argument);
    EXPECT_THROW((void)correlation(frame, model, small), std::invalid_argument);
    EXPECT_THROW((void)correlation(frame, model, kDepth, small), std::invalid_argument);
    EXPECT_THROW((void)correlation({}, model, small), std::invalid_argument);
}

} // namespace kinfu::test
