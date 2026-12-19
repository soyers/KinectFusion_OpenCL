#pragma once

#include <cmath>
#include <cstdint>
#include <random>

namespace synthetic {

// Deterministic standard normal samples. std::normal_distribution is implementation defined, so
// the Box-Muller transform is spelled out to get the same noise with every standard library. The
// sensor noise model of the synthetic scene draws them. The header needs no OpenCV, unlike the
// scene, so that tests built without OpenCV (KINFU_BUILD_APP=OFF) can draw them as well.
class NormalSampler {
public:
    explicit NormalSampler(std::uint32_t seed) : engine(seed) {}

    double operator()()
    {
        if (hasSpare) {
            hasSpare = false;
            return spare;
        }
        // (k + 0.5) / 2^32 lies in (0, 1), so the logarithm is finite
        const double u1 = (static_cast<double>(engine()) + 0.5) / 4294967296.0;
        const double u2 = (static_cast<double>(engine()) + 0.5) / 4294967296.0;
        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = 2.0 * 3.14159265358979323846 * u2;
        spare = radius * std::sin(angle);
        hasSpare = true;
        return radius * std::cos(angle);
    }

private:
    std::mt19937 engine;
    bool hasSpare = false;
    double spare = 0.0;
};

} // namespace synthetic
