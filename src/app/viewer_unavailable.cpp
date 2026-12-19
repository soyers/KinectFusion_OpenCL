// The Viewer of a build without KINFU_WITH_VIEWER: the program runs only with --headless
#include "viewer.hpp"

#include <stdexcept>

namespace kinfu::app {

Viewer::Viewer(const Intrinsics& intrinsics) : intrinsics_(intrinsics)
{
    throw std::runtime_error(
        "kinect_fusion was built without the viewer (KINFU_WITH_VIEWER=OFF): run it with --headless");
}

// Not reached: no Viewer can be constructed
void Viewer::show(const cl::CommandQueue&, const Pipeline&) const
{
}

} // namespace kinfu::app
