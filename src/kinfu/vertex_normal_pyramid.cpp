#include "kinfu/vertex_normal_pyramid.hpp"

#include <utility>

#include "camera.hpp"
#include "kinfu/gpu/buffer.hpp"

namespace kinfu {
namespace {

// Bytes of a planar map of float3 values of an image of the size of intrinsics
std::size_t mapBytes(const Intrinsics& intrinsics)
{
    return 3 * sizeof(float) * pixelCount(intrinsics);
}

} // namespace

VertexNormalPyramid::VertexNormalPyramid(const cl::Context& context, const Intrinsics& intrinsics)
{
    allocate(context, intrinsics, 0);
}

VertexNormalPyramid::VertexNormalPyramid(const cl::Context& context, const Intrinsics& intrinsics,
                                         cl::Buffer vertices, cl::Buffer normals)
{
    gpu::requireSize(vertices, mapBytes(validated(intrinsics)), "the vertex map of level 0");
    gpu::requireSize(normals, mapBytes(intrinsics), "the normal map of level 0");
    allocate(context, intrinsics, 1);
    levels_[0] = {intrinsics.width, intrinsics.height, std::move(vertices), std::move(normals)};
}

void VertexNormalPyramid::allocate(const cl::Context& context, const Intrinsics& intrinsics, int firstLevel)
{
    validatedForPyramid(intrinsics);
    for (int l = firstLevel; l < kPyramidLevels; ++l) {
        const Intrinsics level = intrinsics.level(l);
        levels_[static_cast<std::size_t>(l)] = {
            level.width, level.height,
            gpu::createBuffer(context, CL_MEM_READ_WRITE, mapBytes(level), "the vertex map of a pyramid level"),
            gpu::createBuffer(context, CL_MEM_READ_WRITE, mapBytes(level), "the normal map of a pyramid level")};
    }
}

} // namespace kinfu
