#include "model_agreement.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace kinfu::app {

ModelAgreement modelAgreement(std::span<const float> measuredDepth, std::span<const float> predictedDepth)
{
    if (measuredDepth.size() != predictedDepth.size())
        throw std::invalid_argument("modelAgreement: expected two depth images of the same size");

    std::size_t validMeasurements = 0;
    std::size_t covered = 0;
    double depthDiffSum = 0.0;
    for (std::size_t i = 0; i < measuredDepth.size(); ++i) {
        const float d = measuredDepth[i];
        if (std::isnan(d))
            continue;
        ++validMeasurements;
        const float r = predictedDepth[i];
        if (std::isnan(r))
            continue;
        ++covered;
        depthDiffSum += std::fabs(r - d);
    }
    return {validMeasurements ? static_cast<double>(covered) / static_cast<double>(validMeasurements) : 0.0,
            covered ? depthDiffSum / static_cast<double>(covered) : 0.0};
}

} // namespace kinfu::app
