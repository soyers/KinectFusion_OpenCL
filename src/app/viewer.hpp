#pragma once

#include "kinfu/intrinsics.hpp"
#include "kinfu/pipeline.hpp"

namespace kinfu::app {

// Shows the progress of a reconstruction in windows: the depth and the normals measured in the last
// frame that the pipeline processed (level 0 of its vertex and normal pyramid), and the model that it
// predicted from the pose of the last fused frame. Built with KINFU_WITH_VIEWER=OFF, the constructor
// throws std::runtime_error (viewer_unavailable.cpp replaces viewer.cpp).
class Viewer {
public:
    // For a pipeline of frames of the size of intrinsics
    explicit Viewer(const Intrinsics& intrinsics);

    // Updates the windows from the last frame, its measurement and the model of the pipeline, downloaded
    // with queue. The pipeline computes the measurement now if it did not track the frame. Waits up to
    // the frame period of the camera, so that a sequence plays at most at its speed.
    void show(const cl::CommandQueue& queue, Pipeline& pipeline) const;

private:
    Intrinsics intrinsics_;
};

} // namespace kinfu::app
