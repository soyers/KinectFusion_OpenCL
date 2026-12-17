#include "gpu/program.hpp"

#include <stdexcept>
#include <string>

#include "kinfu/gpu/error.hpp"

namespace kinfu::gpu {

cl::Program buildProgram(const cl::Context& context, const cl::Device& device, std::string_view name,
                         std::initializer_list<std::string_view> sources, std::string_view options)
{
    // OpenCL C 1.2 without options that relax the floating point rules: NaN marks invalid data, and
    // these options let the compiler assume that there is none.
    const std::string buildOptions = "-cl-std=CL1.2 " + std::string(options);
    for (const std::string_view relaxing : {"-cl-fast-relaxed-math", "-cl-finite-math-only",
                                            "-cl-unsafe-math-optimizations"})
        if (buildOptions.find(relaxing) != std::string::npos)
            throw std::invalid_argument("building " + std::string(name) + ": the kernels mark invalid data with NaN, " +
                                        std::string(relaxing) + " would let the compiler assume that there is none");
    try {
        cl::Program program(context, cl::Program::Sources(sources.begin(), sources.end()));
        program.build({device}, buildOptions.c_str());
        return program;
    } catch (const cl::BuildError& error) {
        std::string log;
        for (const auto& [buildDevice, buildLog] : error.getBuildLog())
            log += buildLog;
        throw Error("building " + std::string(name) + " with " + buildOptions + " for " +
                        device.getInfo<CL_DEVICE_NAME>() + " failed:\n" + log,
                    error.err());
    } catch (const cl::Error& error) {
        rethrow("building " + std::string(name), error);
    }
}

} // namespace kinfu::gpu
