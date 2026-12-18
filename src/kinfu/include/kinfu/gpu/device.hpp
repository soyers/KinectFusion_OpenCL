#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string>

#include <CL/opencl.hpp>

namespace kinfu::gpu {

// The environment variable that names the OpenCL device to use, by a substring of the device name,
// for the programs that honour it: kinect_fusion and the tests.
inline constexpr const char* kDeviceVariable = "KINFU_OPENCL_DEVICE";

// The value of KINFU_OPENCL_DEVICE, if it is set and not empty.
[[nodiscard]] std::optional<std::string> deviceNameFromEnvironment();

// What the device selection knows of a device.
struct DeviceCandidate {
    std::string name;
    bool isGpu;
};

// The index of the device to use among candidates (the devices of all platforms, in platform
// order): with a name, the first device whose name contains it, otherwise the first GPU, otherwise
// the first device. Throws std::runtime_error if there is no candidate or none matches the name: a
// run meant for a particular device must not fall back to another one.
[[nodiscard]] std::size_t selectDevice(std::span<const DeviceCandidate> candidates,
                                       const std::optional<std::string>& name);

struct DeviceOptions {
    std::optional<std::string> name; // substring of the device name, see selectDevice
    bool profiling = false;          // the queue records the execution times of its commands
};

// The OpenCL device the reconstruction runs on, selected by selectDevice, with a context and one
// in-order command queue. The components of the library keep reference-counted handles of the
// context and the queue, so they may outlive the Device. Not thread-safe.
class Device {
public:
    explicit Device(const DeviceOptions& options = {});

    // Waits until the commands of the queue have completed, so that none still runs while the
    // program exits: PoCL compiles a kernel when it is first launched, and its compiler crashed
    // when the exiting program destroyed it meanwhile.
    ~Device();
    // One Device per queue, which it waits for
    Device(Device&&) noexcept = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device& operator=(Device&&) = delete;

    [[nodiscard]] const cl::Device& device() const { return device_; }
    [[nodiscard]] const cl::Platform& platform() const { return platform_; }
    [[nodiscard]] const cl::Context& context() const { return context_; }
    [[nodiscard]] const cl::CommandQueue& queue() const { return queue_; }

private:
    cl::Device device_;
    cl::Platform platform_;
    cl::Context context_;
    cl::CommandQueue queue_;
};

} // namespace kinfu::gpu
