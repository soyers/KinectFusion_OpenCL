#include "OpenclFrame.hpp"
#include "helpers.hpp"

#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace
{
std::string kernelDirectory()
{
    const char* fromEnv = std::getenv("KINFU_KERNEL_DIR");
    if (fromEnv != nullptr && fromEnv[0] != '\0')
        return fromEnv;
    return KINFU_KERNEL_DIR;
}

std::string buildLog(cl_program program, cl_device_id device)
{
    size_t logSize = 0;
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &logSize) != CL_SUCCESS || logSize == 0)
        return std::string();
    std::vector<char> log(logSize);
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, log.data(), NULL) != CL_SUCCESS)
        return std::string();
    return std::string(log.data());
}

std::string platformInfo(cl_platform_id platform, cl_platform_info name)
{
    size_t size = 0;
    CHECK_OPENCL_CALL(clGetPlatformInfo(platform, name, 0, NULL, &size));
    std::vector<char> value(size + 1, '\0');
    CHECK_OPENCL_CALL(clGetPlatformInfo(platform, name, size, value.data(), NULL));
    return value.data();
}

std::string deviceInfo(cl_device_id device, cl_device_info name)
{
    size_t size = 0;
    CHECK_OPENCL_CALL(clGetDeviceInfo(device, name, 0, NULL, &size));
    std::vector<char> value(size + 1, '\0');
    CHECK_OPENCL_CALL(clGetDeviceInfo(device, name, size, value.data(), NULL));
    return value.data();
}

cl_program createProgramFromSource(cl_context context, const std::string& kernelDir, const std::string& fileName, cl_device_id device)
{
    cl_int error;

    //Read source file into string
    const std::string path = kernelDir + "/" + fileName;
    std::ifstream ifs(path);
    if (!ifs.is_open())
        throw std::runtime_error("Unable to open OpenCL kernel source " + path + " (set KINFU_KERNEL_DIR to the src directory)");
    std::string programSource((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    // Prepare parameters for program creation
    const char* sourceArray[1] = {programSource.data()};
    size_t lengthArray[1] = {programSource.size()};

    // Create program
    cl_program result = clCreateProgramWithSource(context, 1, sourceArray, lengthArray, &error);
    CHECK_OPENCL_CALL(error);

    // Build program, the kernels include headers from the kernel directory
    const std::string options = "-I " + kernelDir;
    error = clBuildProgram(result, 1, &device, options.c_str(), NULL, NULL);

    //Check build process
    if (error != CL_SUCCESS) {
        std::ostringstream ss;
        ss << "Building OpenCL program " << path << " failed with error " << error << ":\n" << buildLog(result, device);
        clReleaseProgram(result);
        throw std::runtime_error(ss.str());
    }

    return result;
}
}

OpenclFrame::OpenclFrame() : queue(NULL), context(NULL), device(NULL)
{
    //Disable compiler side source caching for NVidia cards since otherwise kernels are not recompiled if only an include of the kernel changes
    //See http://stackoverflow.com/questions/31338520/opencl-clbuildprogram-caches-source-and-does-not-recompile-if-included-source
    setenv("CUDA_CACHE_DISABLE", "1", 1);
    try
    {
        initOpenclFrame();
    }
    catch (...)
    {
        // The destructor is not run for a partially constructed object
        for (std::map<std::string, cl_kernel>::iterator it = kernels.begin(); it != kernels.end(); ++it)
            if (it->second) clReleaseKernel(it->second);
        for (size_t i = 0; i < programs.size(); ++i)
            clReleaseProgram(programs[i]);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
        throw;
    }
}

void OpenclFrame::initOpenclFrame()
{
    //Query for availible platforms
    cl_uint platformCount = 0;
    error = clGetPlatformIDs(0, nullptr, &platformCount);
    //Stop if no platfrom was found
    if (error != CL_SUCCESS || platformCount == 0)
    {
        throw std::runtime_error("No OpenCL platform found");
    }
    std::vector<cl_platform_id> platforms(platformCount);
    CHECK_OPENCL_CALL(clGetPlatformIDs(platformCount, platforms.data(), nullptr));

    //Use the first platform that provides at least one device
    cl_platform_id platform = NULL;
    std::vector<cl_device_id> devices;
    for (cl_uint p = 0; p < platformCount && devices.empty(); ++p)
    {
        cl_uint deviceCount = 0;
        if (clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_ALL, 0, nullptr, &deviceCount) != CL_SUCCESS || deviceCount == 0)
            continue;
        devices.resize(deviceCount);
        CHECK_OPENCL_CALL(clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_ALL, deviceCount, devices.data(), nullptr));
        platform = platforms[p];
    }
    if (devices.empty())
    {
        throw std::runtime_error("No OpenCL device found");
    }
    device = devices[0];

    //Identify the device in the output, results and timings depend on it
    std::cout << "OpenCL platform: " << platformInfo(platform, CL_PLATFORM_NAME) << std::endl;
    std::cout << "OpenCL platform version: " << platformInfo(platform, CL_PLATFORM_VERSION) << std::endl;
    std::cout << "OpenCL device: " << deviceInfo(device, CL_DEVICE_NAME) << std::endl;
    std::cout << "OpenCL device version: " << deviceInfo(device, CL_DEVICE_VERSION) << std::endl;
    std::cout << "OpenCL driver version: " << deviceInfo(device, CL_DRIVER_VERSION) << std::endl;

    //Create context
    const cl_context_properties contextProps [] = {CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties> (platform), 0, 0};
    context = clCreateContext(contextProps, 1, &device, nullptr, nullptr, &error);
    CHECK_OPENCL_CALL(error);

    // Create OpenCL command queue
    queue = clCreateCommandQueue(context, device, 0, &error);
    CHECK_OPENCL_CALL(error);

    // Build program files
    const std::string kernelDir = kernelDirectory();
    for (std::map<std::string, std::vector<std::string>>::iterator programIt = programKernelNameList.begin(); programIt != programKernelNameList.end(); ++programIt) {
        std::cout << "Creating program: " << programIt->first << std::endl;
        cl_program program = createProgramFromSource(context, kernelDir, programIt->first, device);
        programs.push_back(program);
        // Create kernels of each program
        for (std::vector<std::string>::iterator kernelIt = programIt->second.begin(); kernelIt != programIt->second.end(); ++kernelIt) {
            std::cout << "Compiling kernel: " << kernelIt->c_str() << std::endl;
            cl_kernel kernel = clCreateKernel(program, kernelIt->c_str(), &error);
            CHECK_OPENCL_CALL(error);
            kernels[*kernelIt] = kernel;
        }
    }
}

cl_kernel OpenclFrame::kernel(const std::string& name) const
{
    std::map<std::string, cl_kernel>::const_iterator it = kernels.find(name);
    if (it == kernels.end())
        throw std::runtime_error("Unknown OpenCL kernel: " + name);
    return it->second;
}

OpenclFrame::~OpenclFrame()
{
    // Destructors must not throw, errors are only reported
    cl_int err = clFinish(queue);
    if (err != CL_SUCCESS)
        std::cerr << "clFinish failed during shutdown: " << err << std::endl;

    // Release all kernels
    for (std::map<std::string, cl_kernel>::iterator kernelIt = kernels.begin(); kernelIt != kernels.end(); ++kernelIt) {
        clReleaseKernel(kernelIt->second);
    }

    // Release all programs
    for (std::vector<cl_program>::iterator programIt = programs.begin(); programIt != programs.end(); ++programIt) {
        clReleaseProgram(*programIt);
    }

    // Release queue and context
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
}
