#include "model_agreement.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace kinfu::app {

ModelAgreement modelAgreement(const cv::Mat& measuredDepth, const cv::Mat& predictedDepth, float depthTruncation)
{
    if (measuredDepth.type() != CV_32FC1 || predictedDepth.type() != CV_32FC1 ||
        measuredDepth.size() != predictedDepth.size())
        throw std::invalid_argument("modelAgreement: expected two CV_32FC1 depth images of the same size");

    std::size_t validMeasurements = 0;
    std::size_t covered = 0;
    double depthDiffSum = 0.0;
    for (int v = 0; v < measuredDepth.rows; ++v) {
        for (int u = 0; u < measuredDepth.cols; ++u) {
            const float d = measuredDepth.at<float>(v, u);
            if (!isValidDepth(d, depthTruncation))
                continue;
            ++validMeasurements;
            const float r = predictedDepth.at<float>(v, u);
            if (std::isnan(r))
                continue;
            ++covered;
            depthDiffSum += std::fabs(r - d);
        }
    }
    return {validMeasurements ? static_cast<double>(covered) / static_cast<double>(validMeasurements) : 0.0,
            covered ? depthDiffSum / static_cast<double>(covered) : 0.0};
}

bool isValidDepth(float v, float depthTrunc)
{
    return !(std::isnan(v) || v <= 0.01f || v > depthTrunc);
}

} // namespace kinfu::app
