#include "volume_slices.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "planar_image.hpp"

namespace kinfu::app {

void writeVolumeSlices(const float* volume, std::size_t w, std::size_t h, std::size_t d, const std::string& directory,
                       const std::string& name)
{
    std::filesystem::create_directories(directory);
    cv::Mat mSlice(static_cast<int>(h), static_cast<int>(w), CV_32FC1);
    for (std::size_t z = 0; z < d; ++z) {
        const float* start = volume + (w * h * z);
        float maxValue;
        float minValue;
        calcMinMax(start, w * h, minValue, maxValue);
        interleave(mSlice, start);
        cv::patchNaNs(mSlice, std::isnan(minValue) ? 0.0 : minValue);
        if (std::isnan(minValue) || minValue == maxValue)
            mSlice = 0;
        else
            mSlice = (mSlice - minValue) / (maxValue - minValue);
        std::stringstream ss;
        ss << directory << "/" << name << "_" << z << ".png";
        if (!cv::imwrite(ss.str(), mSlice * 255.f))
            throw std::runtime_error("Unable to write " + ss.str());
    }
    std::cout << "printed slices for " << name << " to " << directory << std::endl;
}

} // namespace kinfu::app
