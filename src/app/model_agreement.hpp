#pragma once

#include <span>

namespace kinfu::app {

// How well the model, predicted from the pose of a frame, explains the depth measured in the frame
struct ModelAgreement {
    double coverage;         // share of the valid measured depths for which the model predicts a depth
    double meanAbsDepthDiff; // mean absolute difference between predicted and measured depth in metres
};

// measuredDepth and predictedDepth are depth images of the same size in metres, row by row (the depth
// of Pipeline::measurement and of Pipeline::model), NaN where the measured depth is invalid or the
// model predicts no surface. Both values are 0 if nothing can be compared. Throws
// std::invalid_argument if the images have different numbers of pixels.
ModelAgreement modelAgreement(std::span<const float> measuredDepth, std::span<const float> predictedDepth);

} // namespace kinfu::app
