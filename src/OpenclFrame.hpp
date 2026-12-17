#ifndef OPENCL_FRAME_HPP
#define OPENCL_FRAME_HPP

#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif

#include <map>
#include <string>
#include <vector>

// OpenCL context and command queue of the first device found, and the kernels of the
// reconstruction. The kernel sources are compiled into the program (see cmake/EmbedKernels.cmake),
// so it needs no files at run time and can be started from anywhere.
class OpenclFrame
{
    public:
        // extraBuildOptions are appended to the build options of every program, e.g. -Werror
        explicit OpenclFrame(const std::string& extraBuildOptions = "");
        ~OpenclFrame();
        // Returns the kernel with the given name, throws if it does not exist
        cl_kernel kernel(const std::string& name) const;
        std::map<std::string, cl_kernel> kernels;
        cl_command_queue queue;
        cl_context context;
        cl_device_id device;
    private:
        std::vector<cl_program> programs;
        cl_int error;
        void initOpenclFrame(const std::string& extraBuildOptions);

        //make non-copyable
        OpenclFrame(const OpenclFrame&);
        OpenclFrame& operator=(const OpenclFrame&);
};
#endif
