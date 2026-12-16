#ifndef OPENCL_FRAME_HPP
#define OPENCL_FRAME_HPP

#ifndef __OPENCL_C_VERSION__
#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif
#endif

#include <string>
#include <vector>
#include <fstream>
#include <map>

#include <iostream>
#include <cstring>

// Directory that contains the "cl" kernel folder and the headers included by the kernels.
// It is set by CMake to the absolute source directory so the program can be started from any
// working directory. It can be overridden at runtime with the KINFU_KERNEL_DIR environment variable.
#ifndef KINFU_KERNEL_DIR
    #define KINFU_KERNEL_DIR "src"
#endif

class OpenclFrame
{
    public:
        OpenclFrame();
        ~OpenclFrame();
        // Returns the kernel with the given name, throws if it does not exist
        cl_kernel kernel(const std::string& name) const;
        std::map<std::string, cl_kernel> kernels;
        cl_command_queue queue;
        cl_context context;
        cl_device_id device;
    private:
        // Kernel source files relative to the kernel directory and the kernels they contain
        std::map<std::string, std::vector<std::string>> programKernelNameList
        {
            {"cl/vertexMap.cl", {"vertexMap_kernel"}},
            {"cl/normalMap.cl", {"normalMap_kernel"}},
            {"cl/tsdfIntegration.cl", {"tsdfIntegration_kernel"}},
            {"cl/raycastVolume.cl", {"raycastVolume_kernel"}},
            {"cl/mipmap.cl", {"mipmap_kernel"}},
            {"cl/transformVertNorm.cl", {"transformVertNorm_kernel"}}
        };
        std::vector<cl_program> programs;
        cl_int error;
        void initOpenclFrame();

        //make non-copyable
        OpenclFrame(const OpenclFrame&);
        OpenclFrame& operator=(const OpenclFrame&);
};
#endif
