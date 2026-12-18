#pragma once

#include <initializer_list>
#include <string_view>

#include <CL/opencl.hpp>

namespace kinfu::gpu {

// Builds the concatenation of sources (embedded kernel files, see cmake/EmbedKernels.cmake) for
// device as OpenCL C 1.2 with options appended to the build options. Throws Error with the build log
// if the build fails; name identifies the program in that message. Throws std::invalid_argument for
// options that let the compiler assume that there is no NaN (-cl-fast-relaxed-math,
// -cl-finite-math-only, -cl-unsafe-math-optimizations).
[[nodiscard]] cl::Program buildProgram(const cl::Context& context, const cl::Device& device, std::string_view name,
                                       std::initializer_list<std::string_view> sources, std::string_view options);

} // namespace kinfu::gpu
