#include "kinfu/gpu/device.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "kinfu/gpu/error.hpp"

namespace kinfu::gpu {
namespace {

std::vector<cl::Device> allDevices()
{
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    std::vector<cl::Device> devices;
    for (const cl::Platform& platform : platforms) {
        std::vector<cl::Device> platformDevices;
        platform.getDevices(CL_DEVICE_TYPE_ALL, &platformDevices);
        devices.insert(devices.end(), platformDevices.begin(), platformDevices.end());
    }
    return devices;
}

cl::Device findDevice(const std::optional<std::string>& name)
{
    const std::vector<cl::Device> devices = allDevices();
    std::vector<DeviceCandidate> candidates;
    for (const cl::Device& device : devices) {
        const bool isGpu = (device.getInfo<CL_DEVICE_TYPE>() & CL_DEVICE_TYPE_GPU) != 0;
        candidates.push_back({device.getInfo<CL_DEVICE_NAME>(), isGpu});
    }
    return devices[selectDevice(candidates, name)];
}

} // namespace

std::optional<std::string> deviceNameFromEnvironment()
{
    const char* value = std::getenv(kDeviceVariable);
    if (value == nullptr || *value == '\0')
        return std::nullopt;
    return value;
}

std::size_t selectDevice(std::span<const DeviceCandidate> candidates, const std::optional<std::string>& name)
{
    if (candidates.empty())
        throw std::runtime_error("No OpenCL device found");
    if (name) {
        const auto match = std::ranges::find_if(candidates, [&name](const DeviceCandidate& candidate) {
            return candidate.name.find(*name) != std::string::npos;
        });
        if (match == candidates.end()) {
            std::string available;
            for (const DeviceCandidate& candidate : candidates)
                available += "\n  " + candidate.name;
            throw std::runtime_error("No OpenCL device name contains \"" + *name + "\", the devices are:" + available);
        }
        return static_cast<std::size_t>(match - candidates.begin());
    }
    const auto gpu = std::ranges::find_if(candidates, &DeviceCandidate::isGpu);
    return gpu == candidates.end() ? 0 : static_cast<std::size_t>(gpu - candidates.begin());
}

Device::Device(const DeviceOptions& options)
try : device_(findDevice(options.name)),
      platform_(device_.getInfo<CL_DEVICE_PLATFORM>()),
      context_(device_),
      queue_(context_, device_, options.profiling ? CL_QUEUE_PROFILING_ENABLE : 0) {
} catch (const cl::Error& error) {
    rethrow("setting up the OpenCL device", error);
}

Device::~Device()
{
    // A moved-from Device has no queue. A destructor cannot report an error.
    if (queue_() != nullptr)
        clFinish(queue_());
}

} // namespace kinfu::gpu
