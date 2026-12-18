#pragma once

#include <cstddef>
#include <span>
#include <string>

namespace kinfu::app {

// Writes every z slice of the w x h x d volume as the image <directory>/<name>_<z>.png, scaled from
// the valid range of the slice to [0, 255]. Unobserved (NaN) voxels appear like the minimum.
// Creates directory if necessary. Throws std::invalid_argument unless volume has w * h * d values,
// and std::runtime_error if an image can not be written.
void writeVolumeSlices(std::span<const float> volume, std::size_t w, std::size_t h, std::size_t d,
                       const std::string& directory, const std::string& name);

} // namespace kinfu::app
