#pragma once

namespace kinfu {

// Whether the volume of a Pipeline is placed in the scene, see Pipeline::processFrame. Poses of
// cameras in the volume frame are only comparable within one placement.
enum class VolumePlacement {
    None,        // no volume is placed: before the first frame that places it, or after a discarded placement
    Provisional, // a frame without a pose placed the volume, a failing frame can still discard it
    Confirmed    // for the rest of the sequence: by a given pose or by a tracked frame with enough inliers
};

} // namespace kinfu
