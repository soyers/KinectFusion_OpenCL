#include "volume_slices.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "planar_image.hpp"

namespace kinfu::app {

void writeVolumeSlices(std::span<const float> volume, std::size_t w, std::size_t h, std::size_t d,
                       const std::string& directory, const std::string& name)
{
    if (volume.size() != w * h * d)
        throw std::invalid_argument("writeVolumeSlices: the volume has " + std::to_string(volume.size()) +
                                    " values instead of " + std::to_string(w * h * d));
    std::filesystem::create_directories(directory);
    cv::Mat mSlice(static_cast<int>(h), static_cast<int>(w), CV_32FC1);
    for (std::size_t z = 0; z < d; ++z) {
        const std::span<const float> slice = volume.subspan(w * h * z, w * h);
        const ValueRange range = validRange(slice);
        interleave(mSlice, slice);
        cv::patchNaNs(mSlice, std::isnan(range.min) ? 0.0 : range.min);
        if (std::isnan(range.min) || range.min == range.max)
            mSlice = 0;
        else
            mSlice = (mSlice - range.min) / (range.max - range.min);
        std::stringstream ss;
        ss << directory << "/" << name << "_" << z << ".png";
        if (!cv::imwrite(ss.str(), mSlice * 255.f))
            throw std::runtime_error("Unable to write " + ss.str());
    }
    std::cout << "printed slices for " << name << " to " << directory << std::endl;
}

} // namespace kinfu::app
