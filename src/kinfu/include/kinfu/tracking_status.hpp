#pragma once

#include <string_view>

namespace kinfu {

// The outcome of tracking the camera of a frame. Unless it is Ok, the frame is not fused, and the pose
// and the model prediction of the last fused frame stay, or the provisional placement of the volume
// is discarded (see Pipeline::processFrame).
enum class TrackingStatus {
    // The motion passed the checks of the solver and the plausibility gate. It is not verified: a
    // motion beyond the reach of the initial guess can be Ok with a wrong pose.
    Ok,
    // Too few pixels could be associated with the model, or a frame has too few valid depths to place
    // the volume (see Pipeline::processFrame)
    NotEnoughCorrespondences,
    // The motion or the share of associated pixels is implausible, the model does not confirm the pose after a
    // failed frame or a replaced pose, or its colors contradict the pose (see Pipeline::processFrame)
    Implausible,
    Diverged // the solution is not finite
};

// The name of status as it is written in the code, e.g. "NotEnoughCorrespondences", for logs
[[nodiscard]] constexpr std::string_view nameOf(TrackingStatus status)
{
    switch (status) {
    case TrackingStatus::Ok:
        return "Ok";
    case TrackingStatus::NotEnoughCorrespondences:
        return "NotEnoughCorrespondences";
    case TrackingStatus::Implausible:
        return "Implausible";
    case TrackingStatus::Diverged:
        return "Diverged";
    }
    return "unknown";
}

} // namespace kinfu
