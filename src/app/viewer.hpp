#pragma once

#include <opencv2/core.hpp>

#include "kinfu/intrinsics.hpp"
#include "kinfu/pipeline.hpp"

namespace kinfu::app {

// Shows the progress of a reconstruction in windows: the depth and the normals measured in the last
// frame that the pipeline processed (level 0 of its vertex and normal pyramid), and the model that it
// predicted from the pose of the last fused frame
class Viewer {
public:
    // For a pipeline of frames of the size of intrinsics
    explicit Viewer(const Intrinsics& intrinsics);

    // Updates the windows. measuredDepth and predictedDepth: CV_32FC1 [m], NaN where there is no
    // surface. Waits up to the frame period of the camera, so that a sequence plays at most at its
    // speed.
    void show(const cl::CommandQueue& queue, const Pipeline& pipeline, const cv::Mat& measuredDepth,
              const cv::Mat& predictedDepth) const;

private:
    Intrinsics intrinsics_;
};

} // namespace kinfu::app
