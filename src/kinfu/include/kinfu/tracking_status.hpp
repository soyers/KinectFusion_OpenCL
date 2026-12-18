#pragma once

namespace kinfu {

// The outcome of tracking the camera of a frame. Unless it is Ok, the frame is not fused, and the pose
// and the model prediction of the previous frame stay.
enum class TrackingStatus {
    Ok,
    NotEnoughCorrespondences, // too few pixels could be associated with the model
    Implausible,              // the motion or the share of associated pixels is implausible
    Diverged                  // the solution is not finite
};

} // namespace kinfu
