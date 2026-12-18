#include "kinfu/vertex_normal_pyramid.hpp"

#include "camera.hpp"
#include "kinfu/gpu/buffer.hpp"

namespace kinfu {

VertexNormalPyramid::VertexNormalPyramid(const cl::Context& context, const Intrinsics& intrinsics)
{
    validatedForPyramid(intrinsics);
    for (int l = 0; l < kPyramidLevels; ++l) {
        const Intrinsics level = intrinsics.level(l);
        const std::size_t bytes = 3 * sizeof(float) * pixelCount(level);
        levels_[static_cast<std::size_t>(l)] = {
            level.width, level.height,
            gpu::createBuffer(context, CL_MEM_READ_WRITE, bytes, "the vertex map of a pyramid level"),
            gpu::createBuffer(context, CL_MEM_READ_WRITE, bytes, "the normal map of a pyramid level")};
    }
}

} // namespace kinfu
