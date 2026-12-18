#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

#include <CL/opencl.hpp>

namespace kinfu::gpu {

// Symbolic name of an OpenCL error code, e.g. "CL_OUT_OF_RESOURCES".
[[nodiscard]] std::string_view errorName(cl_int code);

// A failed OpenCL call of the library. what() says what the library was doing, which OpenCL
// function failed and with which error, e.g. "raycasting the volume: clEnqueueNDRangeKernel failed
// with CL_OUT_OF_RESOURCES (-5)".
class Error : public std::runtime_error {
public:
    Error(const std::string& message, cl_int code);

    [[nodiscard]] cl_int code() const noexcept { return code_; }

private:
    cl_int code_;
};

// Throws the Error of an OpenCL call that failed with error while the library was doing context
// (e.g. "raycasting the volume"). The C++ bindings report only the function and the code.
[[noreturn]] void rethrow(std::string_view context, const cl::Error& error);

} // namespace kinfu::gpu
