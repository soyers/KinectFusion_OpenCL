#pragma once

namespace kinfu {

// Whether the volume of a Pipeline is placed in the scene, see Pipeline::processFrame. Poses of
// cameras in the volume frame are only comparable within one placement. A provisional placement is
// discarded by the failure of a frame that has enough valid depths to place the volume; the failure of
// a frame with fewer valid depths leaves it.
enum class VolumePlacement {
    None,        // no volume is placed: before the first frame that places it, or after a discarded placement
    Provisional, // a frame without a pose placed the volume, and no frame has been fused into it since
    Confirmed    // a frame was fused at a given pose, or tracked after the frame that placed the volume
};

} // namespace kinfu
