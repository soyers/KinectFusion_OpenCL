#include "depth_consistency.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "kinfu/preprocessing.hpp"

namespace kinfu {
namespace {

// The difference of two depths of the same surface at depth z [m]: the error of a pose that the tracking
// can correct and of the model, and the noise of the sensor
float tolerance(float z)
{
    return 0.02f + 2.f * kDepthNoiseCoefficient * z * z;
}

} // namespace

bool depthsAgree(float measured, float predicted)
{
    return std::fabs(measured - predicted) <= tolerance(measured);
}

DepthConsistency compareDepths(std::span<const float> measured, std::span<const float> predicted, int width,
                               int height)
{
    const auto columns = static_cast<std::size_t>(width);
    const auto rows = static_cast<std::size_t>(height);
    if (width < 0 || height < 0 || measured.size() != columns * rows || predicted.size() != columns * rows)
        throw std::invalid_argument("compareDepths: the images must have width x height pixels");
    DepthConsistency result;
    for (std::size_t v = 0; v < rows; ++v) {
        for (std::size_t u = 0; u < columns; ++u) {
            const float z = measured[v * columns + u];
            if (std::isnan(z))
                continue;
            ++result.measured;
            const float model = predicted[v * columns + u];
            if (std::isnan(model))
                continue;
            ++result.predicted;
            bool agrees = false;
            for (std::size_t y = v > 0 ? v - 1 : 0; y <= std::min(v + 1, rows - 1); ++y) {
                // False for a neighbour without a predicted depth
                for (std::size_t x = u > 0 ? u - 1 : 0; x <= std::min(u + 1, columns - 1); ++x)
                    agrees = agrees || depthsAgree(z, predicted[y * columns + x]);
            }
            if (agrees)
                ++result.agreeing;
            else if (z > model)
                ++result.behind;
        }
    }
    return result;
}

} // namespace kinfu
