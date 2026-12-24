#include "camera.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace kinfu {

const Intrinsics& validated(const Intrinsics& intrinsics)
{
    if (intrinsics.width <= 0 || intrinsics.height <= 0)
        throw std::invalid_argument("Intrinsics: the image size must be positive");
    if (pixelCount(intrinsics) > kMaxPixels)
        throw std::invalid_argument("Intrinsics: the image must not have more than " + std::to_string(kMaxPixels) +
                                    " pixels");
    const auto positiveAndFinite = [](float value) { return value > 0.f && std::isfinite(value); };
    if (!positiveAndFinite(intrinsics.fx) || !positiveAndFinite(intrinsics.fy))
        throw std::invalid_argument("Intrinsics: the focal lengths must be positive and finite");
    if (!std::isfinite(intrinsics.cx) || !std::isfinite(intrinsics.cy))
        throw std::invalid_argument("Intrinsics: the principal point must be finite");
    return intrinsics;
}

const Intrinsics& validatedForPyramid(const Intrinsics& intrinsics)
{
    const Intrinsics coarsest = validated(intrinsics).level(kPyramidLevels - 1);
    if (coarsest.width < 1 || coarsest.height < 1)
        throw std::invalid_argument("Intrinsics: the image is too small for the pyramid of the tracking");
    return intrinsics;
}

int validatedImages(const Intrinsics& intrinsics, int images)
{
    if (images < 1 || static_cast<std::size_t>(images) > kMaxPixels / pixelCount(validated(intrinsics)))
        throw std::invalid_argument("Intrinsics: maps cannot hold " + std::to_string(images) + " images of " +
                                    std::to_string(intrinsics.width) + " x " + std::to_string(intrinsics.height) +
                                    " pixels");
    return images;
}

Eigen::Matrix3f cameraMatrix(const Intrinsics& intrinsics)
{
    Eigen::Matrix3f k;
    k << intrinsics.fx, 0.f, intrinsics.cx,
        0.f, intrinsics.fy, intrinsics.cy,
        0.f, 0.f, 1.f;
    return k;
}

std::size_t pixelCount(const Intrinsics& intrinsics)
{
    return static_cast<std::size_t>(intrinsics.width) * static_cast<std::size_t>(intrinsics.height);
}

} // namespace kinfu
