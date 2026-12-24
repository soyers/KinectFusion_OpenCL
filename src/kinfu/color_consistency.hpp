#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include "kinfu/intrinsics.hpp"

namespace kinfu {

// The cells around a cell whose mean it is compared with, see correlateColors
enum class Surroundings {
    // All of them. Tells places of the same shape apart best, but where a large part of the frame shows something that
    // the model does not contain, such as a bright object in front of a dull background, it changes the mean of the
    // cells next to it, and the colors can contradict at the right pose.
    All,
    // Only those where the depths agree and the model has a color
    Compared,
};

// The correlation of the colors of a frame with those that the model predicts for its pose, from -1 to 1, or
// nothing if the frame or the model has too little contrast to tell, as without colors.
//
// Both are compared in cells of some pixels, where the depths agree and the model has a color, which black is not.
// What counts is the difference of a cell from the mean of its surroundings: the exposure and the white balance of
// the camera, its vignetting and light that has changed since the model was mapped change it little, but for a
// factor. The best correlation of the frame shifted by up to one cell is taken: the color camera does not take its
// image at the same time as the depth camera, and while the camera turns, the two do not show the same view.
//
// bgr: the colors of the frame as in DepthFrameView, whose size is that of intrinsics. The other images have the
// size of its pyramid level: the depths of the frame and of the prediction, NaN where there is none, and the colors
// of the prediction, planar RGB in [0, 1]. Throws std::invalid_argument if an image has another size.
[[nodiscard]] std::optional<double> correlateColors(std::span<const std::uint8_t> bgr, const Intrinsics& intrinsics,
                                                    int level, std::span<const float> measuredDepth,
                                                    std::span<const float> predictedDepth,
                                                    std::span<const float> predictedColors,
                                                    Surroundings surroundings = Surroundings::All);

} // namespace kinfu
