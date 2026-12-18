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
// allocated once; the components that fill them take the pyramid by non-const reference.
class VertexNormalPyramid {
public:
    struct Level {
        int width;
        int height;
        cl::Buffer vertices;
        cl::Buffer normals;
    };

    // Allocates the (uninitialized) maps of all levels. Throws std::invalid_argument for invalid
    // intrinsics or an image too small for the pyramid, and gpu::Error if the device cannot
    // allocate the maps.
    VertexNormalPyramid(const cl::Context& context, const Intrinsics& intrinsics);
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

private:
    std::array<Level, kPyramidLevels> levels_;
};

} // namespace kinfu
