#pragma once

#include <array>
#include <cstddef>

#include <CL/opencl.hpp>

#include "kinfu/icp_settings.hpp"
#include "kinfu/intrinsics.hpp"

namespace kinfu {

// Vertex and normal maps of one depth image at kPyramidLevels resolutions (Intrinsics::level),
// in the camera frame of that image. Each map is a planar float buffer: the x components of
// all pixels in row-major order, then the y components, then the z components. Invalid
// entries are NaN; normals are unit vectors pointing away from the camera. The buffers are
// allocated once; the components that fill them take the pyramid by non-const reference. The
// model pyramid adopts the maps of the raycast as its level 0 (see the second constructor).
//
// A pyramid can hold several images of the same size, for components that work on all of them in one launch.
// The map of an image then follows that of the image before it in the same buffer.
class VertexNormalPyramid {
public:
    struct Level {
        int width;
        int height;
        cl::Buffer vertices;
        cl::Buffer normals;
    };

    // Allocates the (uninitialized) maps of all levels. Throws std::invalid_argument for invalid
    // intrinsics, an image too small for the pyramid or a number of images that is not positive or too
    // large for the indices of the kernels, and gpu::Error if the device cannot allocate the maps.
    VertexNormalPyramid(const cl::Context& context, const Intrinsics& intrinsics, int images = 1);
    // Adopts the vertex and normal maps of images of the size of intrinsics as level 0, without
    // copying them, and allocates the maps of the other levels: the pyramid of the model shares
    // the maps of Raycaster::vertices and Raycaster::normals, so that it holds the last raycast.
    // Throws std::invalid_argument also if a map does not have the size of the images.
    VertexNormalPyramid(const cl::Context& context, const Intrinsics& intrinsics, cl::Buffer vertices,
                        cl::Buffer normals, int images = 1);
    // A copy would share the maps
    VertexNormalPyramid(const VertexNormalPyramid&) = delete;
    VertexNormalPyramid& operator=(const VertexNormalPyramid&) = delete;
    VertexNormalPyramid(VertexNormalPyramid&&) = default;
    VertexNormalPyramid& operator=(VertexNormalPyramid&&) = default;
    ~VertexNormalPyramid() = default;

    [[nodiscard]] const Level& level(int l) const { return levels_.at(static_cast<std::size_t>(l)); }

    // Whether the pyramid was allocated for images of the size of intrinsics.
    [[nodiscard]] bool fits(const Intrinsics& intrinsics) const
    {
        return level(0).width == intrinsics.width && level(0).height == intrinsics.height;
    }
    [[nodiscard]] int images() const { return images_; }

private:
    // Checks the intrinsics and allocates the maps of the levels from firstLevel on.
    void allocate(const cl::Context& context, const Intrinsics& intrinsics, int firstLevel);

    int images_;
    std::array<Level, kPyramidLevels> levels_;
};

} // namespace kinfu
