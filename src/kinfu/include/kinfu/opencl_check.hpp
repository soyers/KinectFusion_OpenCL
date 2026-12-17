#pragma once

#include <sstream>
#include <stdexcept>

#include <CL/cl.h>

namespace kinfu {

// Throws if an OpenCL call failed, naming the place of the call
inline void checkOpenclCall(cl_int error, const char* file, int line)
{
    if (error != CL_SUCCESS) {
        std::ostringstream ss;
        ss << file << ", line " << line << ": OpenCL error " << error;
        throw std::runtime_error(ss.str());
    }
}

} // namespace kinfu

// Checks the result of an OpenCL call, which is evaluated exactly once
#define CHECK_OPENCL_CALL(call) ::kinfu::checkOpenclCall((call), __FILE__, __LINE__)
