#include "kinfu/vertex_normal_pyramid.hpp"

#include <utility>

#include "camera.hpp"
#include "kinfu/gpu/buffer.hpp"

namespace kinfu {
namespace {

// Bytes of the planar maps of float3 values of images of the size of intrinsics
std::size_t mapBytes(const Intrinsics& intrinsics, int images)
{
    return 3 * sizeof(float) * pixelCount(intrinsics) * static_cast<std::size_t>(images);
}

} // namespace

VertexNormalPyramid::VertexNormalPyramid(const cl::Context& context, const Intrinsics& intrinsics, int images)
    : images_(validatedImages(intrinsics, images))
{
    allocate(context, intrinsics, 0);
}

VertexNormalPyramid::VertexNormalPyramid(const cl::Context& context, const Intrinsics& intrinsics,
                                         cl::Buffer vertices, cl::Buffer normals, int images)
    : images_(validatedImages(intrinsics, images))
{
    gpu::requireSize(vertices, mapBytes(intrinsics, images), "the vertex map of level 0");
    gpu::requireSize(normals, mapBytes(intrinsics, images), "the normal map of level 0");
    allocate(context, intrinsics, 1);
    levels_[0] = {intrinsics.width, intrinsics.height, std::move(vertices), std::move(normals)};
}

void VertexNormalPyramid::allocate(const cl::Context& context, const Intrinsics& intrinsics, int firstLevel)
{
    validatedForPyramid(intrinsics);
    for (int l = firstLevel; l < kPyramidLevels; ++l) {
        const Intrinsics level = intrinsics.level(l);
        const std::size_t bytes = mapBytes(level, images_);
        levels_[static_cast<std::size_t>(l)] = {
            level.width, level.height,
            gpu::createBuffer(context, CL_MEM_READ_WRITE, bytes, "the vertex map of a pyramid level"),
            gpu::createBuffer(context, CL_MEM_READ_WRITE, bytes, "the normal map of a pyramid level")};
    }
}

} // namespace kinfu
