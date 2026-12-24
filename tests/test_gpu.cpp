// Tests of the GPU layer of the library: device selection, program building, buffers, time
// measurement and error reporting.
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gpu/launch.hpp"
#include "gpu/program.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/device.hpp"
#include "kinfu/gpu/error.hpp"
#include "kinfu/gpu/stopwatch.hpp"

namespace kinfu::test {
namespace {

// The device the tests run on, see gpu::deviceNameFromEnvironment
gpu::Device testDevice(bool profiling = false)
{
    return gpu::Device({.name = gpu::deviceNameFromEnvironment(), .profiling = profiling});
}

// The message of the exception of type E that f throws, empty if it throws none
template <typename E, typename F>
std::string messageOf(F f)
{
    try {
        f();
    } catch (const E& error) {
        return error.what();
    }
    return {};
}

const std::vector<gpu::DeviceCandidate> kDevices = {
    {"cpu-haswell-AMD Ryzen 5 7430U", false},
    {"AMD Radeon Graphics (radeonsi, renoir)", true},
    {"Second GPU", true},
};

} // namespace

TEST(DeviceSelection, PrefersTheFirstGpu)
{
    EXPECT_EQ(gpu::selectDevice(kDevices, std::nullopt), 1u);
}

TEST(DeviceSelection, FallsBackToTheFirstDevice)
{
    const std::vector<gpu::DeviceCandidate> devices = {{"CPU", false}, {"Accelerator", false}};
    EXPECT_EQ(gpu::selectDevice(devices, std::nullopt), 0u);
}

TEST(DeviceSelection, SelectsTheFirstDeviceWhoseNameContainsTheName)
{
    EXPECT_EQ(gpu::selectDevice(kDevices, "radeonsi"), 1u);
    EXPECT_EQ(gpu::selectDevice(kDevices, "GPU"), 2u);
    // Also a CPU while there is a GPU
    EXPECT_EQ(gpu::selectDevice(kDevices, "cpu"), 0u);
}

TEST(DeviceSelection, FailsIfNoDeviceMatchesTheName)
{
    // No fallback: a run meant for a particular device must not run on another one
    const std::string message = messageOf<std::runtime_error>([] { (void)gpu::selectDevice(kDevices, "NVIDIA"); });
    EXPECT_NE(message.find("\"NVIDIA\""), std::string::npos) << message;
    EXPECT_NE(message.find("AMD Radeon Graphics (radeonsi, renoir)"), std::string::npos) << message;
}

TEST(DeviceSelection, FailsWithoutDevices)
{
    EXPECT_THROW((void)gpu::selectDevice({}, std::nullopt), std::runtime_error);
}

TEST(DeviceSelection, ReadsTheNameFromTheEnvironment)
{
    const char* original = std::getenv(gpu::kDeviceVariable);
    const std::optional<std::string> saved = original ? std::optional<std::string>(original) : std::nullopt;

    ASSERT_EQ(setenv(gpu::kDeviceVariable, "radeonsi", 1), 0);
    EXPECT_EQ(gpu::deviceNameFromEnvironment(), "radeonsi");
    ASSERT_EQ(setenv(gpu::kDeviceVariable, "", 1), 0);
    EXPECT_EQ(gpu::deviceNameFromEnvironment(), std::nullopt);
    ASSERT_EQ(unsetenv(gpu::kDeviceVariable), 0);
    EXPECT_EQ(gpu::deviceNameFromEnvironment(), std::nullopt);

    if (saved)
        setenv(gpu::kDeviceVariable, saved->c_str(), 1);
}

TEST(Device, SelectsTheDeviceByName)
{
    const std::string name = testDevice().device().getInfo<CL_DEVICE_NAME>();
    const gpu::Device device({.name = name});
    EXPECT_EQ(device.device().getInfo<CL_DEVICE_NAME>(), name);
    EXPECT_EQ(device.platform()(), device.device().getInfo<CL_DEVICE_PLATFORM>()());
}

TEST(Device, FailsIfNoDeviceMatchesTheName)
{
    EXPECT_THROW(gpu::Device({.name = "no such OpenCL device"}), std::runtime_error);
}

TEST(Device, HasOneInOrderQueueWithOptionalProfiling)
{
    for (const bool profiling : {false, true}) {
        const gpu::Device device = testDevice(profiling);
        const cl_command_queue_properties properties = device.queue().getInfo<CL_QUEUE_PROPERTIES>();
        EXPECT_EQ(properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0u);
        EXPECT_EQ((properties & CL_QUEUE_PROFILING_ENABLE) != 0, profiling);
        EXPECT_EQ(device.queue().getInfo<CL_QUEUE_CONTEXT>()(), device.context()());
        EXPECT_EQ(device.queue().getInfo<CL_QUEUE_DEVICE>()(), device.device()());
    }
}

TEST(Device, WaitsForItsQueueWhenDestroyed)
{
    // Large enough that the fill still runs when the Device is destroyed without waiting for it
    constexpr std::size_t kBytes = std::size_t{64} << 20;
    cl::Event fill;
    {
        gpu::Device device = testDevice();
        const cl::Buffer buffer(device.context(), CL_MEM_READ_WRITE, kBytes);
        device.queue().enqueueFillBuffer(buffer, 0.f, 0, kBytes, nullptr, &fill);
        // Leaves device without a queue to wait for
        const gpu::Device moved(std::move(device));
    }
    EXPECT_EQ(fill.getInfo<CL_EVENT_COMMAND_EXECUTION_STATUS>(), CL_COMPLETE);
}

TEST(Program, BuildFailureReportsTheBuildLog)
{
    const gpu::Device device = testDevice();
    const std::string source = "#line 1 \"broken.cl\"\n"
                               "__kernel void broken(__global float* out)\n"
                               "{\n"
                               "    out[0] = undefined_value;\n"
                               "}\n";
    try {
        (void)gpu::buildProgram(device.context(), device.device(), "the broken program", {source}, "-DUNUSED=1");
        FAIL() << "the build did not fail";
    } catch (const gpu::Error& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.code(), CL_BUILD_PROGRAM_FAILURE);
        EXPECT_NE(message.find("building the broken program with -cl-std=CL1.2 -DUNUSED=1 for " +
                               device.device().getInfo<CL_DEVICE_NAME>()),
                  std::string::npos)
            << message;
        // The build log of the compiler follows. Where it locates the error depends on the compiler:
        // PoCL follows the #line directive (broken.cl:3), rusticl counts the lines it was given.
        EXPECT_NE(message.find("undefined_value"), std::string::npos) << message;
    }
}

TEST(Program, ConcatenatesTheSourcesAndAppendsTheOptions)
{
    const gpu::Device device = testDevice();
    // The second source uses a definition of the first one. The assignment in the condition draws
    // a warning, which only -Werror turns into an error.
    const std::string definitions = "#define VALUE 3\n";
    const std::string kernel = "__kernel void warns(__global int* out)\n"
                               "{\n"
                               "    int value = 0;\n"
                               "    if (value = VALUE)\n"
                               "        out[0] = value;\n"
                               "}\n";
    EXPECT_NO_THROW((void)gpu::buildProgram(device.context(), device.device(), "warns", {definitions, kernel}, ""));
    EXPECT_THROW((void)gpu::buildProgram(device.context(), device.device(), "warns", {definitions, kernel}, "-Werror"),
                 gpu::Error);
}

TEST(Program, RejectsOptionsThatAssumeThereIsNoNaN)
{
    // With them the build would succeed and the comparisons that reject NaN could be dropped
    const gpu::Device device = testDevice();
    const std::string kernel = "__kernel void is_nan(__global float* out) { out[0] = isnan(out[0]) ? 1.f : 0.f; }\n";
    EXPECT_NO_THROW((void)gpu::buildProgram(device.context(), device.device(), "is_nan", {kernel}, "-Werror"));
    for (const std::string option :
         {"-cl-fast-relaxed-math", "-cl-finite-math-only", "-cl-unsafe-math-optimizations"}) {
        const std::string options = "-Werror " + option;
        EXPECT_EQ(messageOf<std::invalid_argument>([&] {
                      (void)gpu::buildProgram(device.context(), device.device(), "is_nan", {kernel}, options);
                  }),
                  "building is_nan: the kernels mark invalid data with NaN, " + option +
                      " would let the compiler assume that there is none");
    }
}

TEST(Buffer, AllocationBeyondTheDeviceLimitFails)
{
    // OpenCL implementations may create such a buffer and fail only when it is used
    const gpu::Device device = testDevice();
    const auto maxBytes = static_cast<std::size_t>(device.device().getInfo<CL_DEVICE_MAX_MEM_ALLOC_SIZE>());
    try {
        (void)gpu::createBuffer(device.context(), CL_MEM_READ_WRITE, maxBytes + 1, "the test buffer");
        FAIL() << "a buffer of " << maxBytes + 1 << " bytes was created";
    } catch (const gpu::Error& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.code(), CL_INVALID_BUFFER_SIZE);
        EXPECT_EQ(message.rfind("the test buffer needs ", 0), 0u) << message;
        EXPECT_NE(message.find("CL_DEVICE_MAX_MEM_ALLOC_SIZE"), std::string::npos) << message;
    }
}

TEST(Buffer, UploadsAndDownloadsDataOfItsSize)
{
    const gpu::Device device = testDevice();
    const cl::Buffer buffer =
        gpu::createBuffer(device.context(), CL_MEM_READ_WRITE, 3 * sizeof(float), "the test buffer");
    const std::vector<float> values = {1.f, -2.f, 3.5f};
    gpu::upload(device.queue(), buffer, std::span<const float>(values));
    EXPECT_EQ(gpu::download<float>(device.queue(), buffer), values);
    EXPECT_EQ(gpu::download<float>(device.queue(), buffer, 1, 2), std::vector<float>({-2.f, 3.5f}));
    const cl::Buffer other =
        gpu::createBuffer(device.context(), CL_MEM_READ_WRITE, 2 * sizeof(float), "the other test buffer");
    gpu::upload(device.queue(), other, std::span<const float>(std::vector<float>{4.f, 5.f}));
    EXPECT_EQ(gpu::downloadParts<float>(device.queue(), {{buffer, 1}, {other, 0}}, 2),
              std::vector<std::vector<float>>({{-2.f, 3.5f}, {4.f, 5.f}}));

    std::vector<float> tooMany(4);
    EXPECT_THROW(gpu::upload(device.queue(), buffer, std::span<const float>(tooMany)), std::invalid_argument);
    EXPECT_THROW(gpu::download(device.queue(), buffer, std::span<float>(tooMany)), std::invalid_argument);
    // The second part ends behind the buffer
    EXPECT_THROW((void)gpu::downloadParts<float>(device.queue(), {{buffer, 0}, {buffer, 2}}, 2), gpu::Error);
}

TEST(Stopwatch, MeasuresWallClockTime)
{
    // std::clock would measure the CPU time of the process, which does not advance while it sleeps
    gpu::Stopwatch stopwatch(testDevice().queue());
    stopwatch.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    const double elapsed = stopwatch.elapsedMilliseconds();
    EXPECT_GE(elapsed, 50.);
    EXPECT_LT(elapsed, 5000.);
}

// Kernels launched over a grid run in work-groups of gpu::kWorkGroupWidth x gpu::kWorkGroupHeight.
// One that requires a work-group size (reqd_work_group_size, e.g. for a tile in local memory) must
// require that one: launched in another, it would fail with CL_INVALID_WORK_GROUP_SIZE.
TEST(WorkGroup, KernelsThatRequireASizeMustRequireThatOfTheGrid)
{
    const gpu::Device device = testDevice();
    const std::string source = "__kernel void plain(__global float* out) { out[get_global_id(0)] = 1.f; }\n"
                               "__kernel __attribute__((reqd_work_group_size(16, 8, 1)))\n"
                               "void grid(__global float* out) { out[get_global_id(0)] = 1.f; }\n"
                               "__kernel __attribute__((reqd_work_group_size(8, 8, 1)))\n"
                               "void narrower(__global float* out) { out[get_global_id(0)] = 1.f; }\n"
                               "__kernel __attribute__((reqd_work_group_size(128, 1, 1)))\n"
                               "void flat(__global float* out) { out[get_global_id(0)] = 1.f; }\n";
    static_assert(gpu::kWorkGroupWidth == 16 && gpu::kWorkGroupHeight == 8);
    const cl::Program program = gpu::buildProgram(device.context(), device.device(), "work-groups", {source}, "");
    EXPECT_NO_THROW(gpu::checkWorkGroup(cl::Kernel(program, "plain"), device.device()));
    EXPECT_NO_THROW(gpu::checkWorkGroup(cl::Kernel(program, "grid"), device.device()));
    for (const char* name : {"narrower", "flat"}) {
        try {
            gpu::checkWorkGroup(cl::Kernel(program, name), device.device());
            ADD_FAILURE() << "the work-group size required by " << name << " was accepted";
        } catch (const gpu::Error& error) {
            EXPECT_EQ(error.code(), CL_INVALID_WORK_GROUP_SIZE);
            EXPECT_NE(std::string(error.what()).find(std::string("the kernel ") + name + " requires work-groups of"),
                      std::string::npos)
                << error.what();
        }
    }
}

TEST(GpuError, NamesTheErrorCodes)
{
    EXPECT_EQ(gpu::errorName(CL_OUT_OF_RESOURCES), "CL_OUT_OF_RESOURCES");
    EXPECT_EQ(gpu::errorName(CL_INVALID_WORK_GROUP_SIZE), "CL_INVALID_WORK_GROUP_SIZE");
    EXPECT_EQ(gpu::errorName(CL_PLATFORM_NOT_FOUND_KHR), "CL_PLATFORM_NOT_FOUND_KHR");
    EXPECT_EQ(gpu::errorName(-12345), "an unknown OpenCL error");
}

TEST(GpuError, SaysWhatFailedAndHow)
{
    try {
        gpu::rethrow("raycasting the volume", cl::Error(CL_INVALID_KERNEL_ARGS, "clEnqueueNDRangeKernel"));
    } catch (const gpu::Error& error) {
        EXPECT_STREQ(error.what(),
                     "raycasting the volume: clEnqueueNDRangeKernel failed with CL_INVALID_KERNEL_ARGS (-52)");
        EXPECT_EQ(error.code(), CL_INVALID_KERNEL_ARGS);
    }
}

} // namespace kinfu::test
