// Timing of the tracking stages for 640 x 480 depth images of the synthetic scene:
//   current frame  bilateral filter, depth pyramid, vertex and normal maps of all levels, from the
//                  metric depth of the frame on the device (InputFrame, which the pipeline
//                  uploads and converts for the fusion anyway, once before the runs)
//   model pyramid  levels 1 and 2 of the model's vertex and normal maps
//   ICP 4/5/10     4, 5 and 10 iterations on levels 2, 1 and 0 (early exit disabled), each a
//                  reduction kernel and a blocking read of the partial sums
//   ICP early exit the same with the default convergence thresholds
// Every run measures every stage on two in-order queues of the device, one after the other:
//   - with OpenCL profiling: "span" from the start of the stage's first to the end of its last
//     command (for the ICP including the host's solves in between), "kernels" the summed kernel
//     execution times, and "wall clock (profiling)" the host's time for the stage;
//   - without profiling, which costs some time per command on some implementations: "wall clock",
//     the host's time from the first enqueue until the stage is complete (clFinish, for the ICP
//     the return of track).
// Median and 95th percentile over the measured runs after the warm-up runs.
//
// Every ICP iteration is a round trip between device and host (read back, solve, launch), so the
// ICP's wall clock depends on how busy the host is. The output therefore starts with the OpenCL
// platform, device and driver versions (on Mesa's rusticl the driver version is the Mesa version)
// and the load average (/proc/loadavg) and ends with the load average again. Versions that
// OpenCL does not report, e.g. of libclc, have to be recorded with the output, e.g.
//   dpkg-query -W mesa-opencl-icd 'libclc*' 'pocl*'; kinfu_tracking_benchmark
//
//   kinfu_tracking_benchmark [runs [warm-up runs]]
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "kinfu/icp.hpp"
#include "kinfu/input_frame.hpp"
#include "kinfu/preprocessing.hpp"
#include "point_scenes.hpp"
#include "rendered_scenes.hpp"
#include "tracking_environment.hpp"

namespace {

using namespace kinfu;
using namespace kinfu::test;
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// The integer that text is, nothing if it is not one or out of range.
std::optional<int> parseInt(std::string_view text)
{
    int value = 0;
    const char* const end = text.data() + text.size();
    const auto [rest, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || rest != end)
        return std::nullopt;
    return value;
}

std::string loadAverage()
{
    std::ifstream file("/proc/loadavg");
    std::string line;
    return std::getline(file, line) ? line : "unavailable";
}

// Nearest-rank percentile.
double percentile(std::vector<double> values, double p)
{
    std::ranges::sort(values);
    const auto rank = static_cast<std::size_t>(std::ceil(p / 100. * static_cast<double>(values.size())));
    return values[std::clamp<std::size_t>(rank, 1, values.size()) - 1];
}

// Times of one stage over the measured runs [ms].
struct Samples {
    std::vector<double> span;
    std::vector<double> kernels;
    std::vector<double> profiledWallClock;
    std::vector<double> wallClock;

    // Adds a run on the profiling queue, with the events of the stage's commands.
    void addProfiled(const std::vector<cl::Event>& events, double wallClockTime)
    {
        profiledWallClock.push_back(wallClockTime);
        cl_ulong first = std::numeric_limits<cl_ulong>::max();
        cl_ulong last = 0;
        cl_ulong kernelTime = 0;
        for (const cl::Event& event : events) {
            const cl_ulong start = event.getProfilingInfo<CL_PROFILING_COMMAND_START>();
            const cl_ulong end = event.getProfilingInfo<CL_PROFILING_COMMAND_END>();
            first = std::min(first, start);
            last = std::max(last, end);
            if (event.getInfo<CL_EVENT_COMMAND_TYPE>() == CL_COMMAND_NDRANGE_KERNEL)
                kernelTime += end - start;
        }
        span.push_back(static_cast<double>(last - first) * 1e-6);
        kernels.push_back(static_cast<double>(kernelTime) * 1e-6);
    }
};

// The components of the tracking stages on one queue, with their own buffers, and the current frame.
struct Stages {
    cl::CommandQueue queue;
    InputFrame input;
    Preprocessing preprocessing;
    VertexNormalPyramid current;
    VertexNormalPyramid model;
    Icp icp;          // all iterations
    Icp earlyExitIcp; // default convergence thresholds

    Stages(const TrackingEnvironment& env, cl::CommandQueue commandQueue, const Intrinsics& intrinsics,
           const std::vector<std::uint16_t>& raw, const HostMaps& modelLevel0)
        : queue(std::move(commandQueue)),
          input(env.context, queue, openclEnvironment().programs.inputFrame, intrinsics, DepthRange{}),
          preprocessing(env.context, queue, env.preprocessing, intrinsics),
          current(env.context, intrinsics),
          model(env.context, intrinsics),
          icp(env.context, queue, env.icp, intrinsics, allIterations()),
          earlyExitIcp(env.context, queue, env.icp, intrinsics, {})
    {
        input.upload(tumDepthFrame(raw, intrinsics));
        upload(queue, model.level(0), modelLevel0);
        queue.finish(); // the conversion of the frame is not part of a stage
    }

    static IcpSettings allIterations()
    {
        IcpSettings settings;
        settings.minRotationUpdate = 0.;
        settings.minTranslationUpdate = 0.;
        return settings;
    }
};

struct StageSamples {
    Samples currentFrame;
    Samples modelPyramid;
    Samples icp;
    Samples earlyExitIcp;
};

struct IcpResults {
    IcpResult all;
    IcpResult earlyExit;
};

// One run of all stages; with samples, their times are added.
IcpResults run(Stages& stages, bool profiling, StageSamples* samples)
{
    std::vector<cl::Event> currentEvents, modelEvents, icpEvents, earlyExitEvents;
    const auto events = [profiling](std::vector<cl::Event>& list) { return profiling ? &list : nullptr; };
    const Eigen::Isometry3d identity = Eigen::Isometry3d::Identity();

    const Clock::time_point start = Clock::now();
    stages.preprocessing.computeCurrent(stages.input.depth(), stages.current, events(currentEvents));
    stages.queue.finish();
    const Clock::time_point currentDone = Clock::now();
    stages.preprocessing.computeModel(stages.model, events(modelEvents));
    stages.queue.finish();
    const Clock::time_point modelDone = Clock::now();
    const IcpResult all = stages.icp.track(stages.current, stages.model, identity, events(icpEvents));
    const Clock::time_point icpDone = Clock::now();
    const IcpResult earlyExit =
        stages.earlyExitIcp.track(stages.current, stages.model, identity, events(earlyExitEvents));
    const Clock::time_point earlyExitDone = Clock::now();

    if (samples) {
        const auto add = [profiling](Samples& stage, const std::vector<cl::Event>& stageEvents, double time) {
            if (profiling)
                stage.addProfiled(stageEvents, time);
            else
                stage.wallClock.push_back(time);
        };
        add(samples->currentFrame, currentEvents, milliseconds(start, currentDone));
        add(samples->modelPyramid, modelEvents, milliseconds(currentDone, modelDone));
        add(samples->icp, icpEvents, milliseconds(modelDone, icpDone));
        add(samples->earlyExitIcp, earlyExitEvents, milliseconds(icpDone, earlyExitDone));
    }
    return {all, earlyExit};
}

void print(const std::string& name, const IcpResult& result, const Eigen::Isometry3d& truth)
{
    const PoseError error = poseError(result.T_prev_camera, truth);
    std::cout << name << ": status " << static_cast<int>(result.status) << ", iterations "
              << result.statistics.iterations[2] << "/" << result.statistics.iterations[1] << "/"
              << result.statistics.iterations[0] << ", error " << error.translation * 1e3 << " mm, "
              << error.rotationDeg << " deg\n";
}

void report(const std::string& stage, const Samples& samples)
{
    const std::vector<std::pair<std::string, const std::vector<double>*>> rows{
        {"span", &samples.span},
        {"kernels", &samples.kernels},
        {"wall clock (profiling)", &samples.profiledWallClock},
        {"wall clock", &samples.wallClock}};
    for (const auto& [measure, values] : rows)
        std::cout << std::left << std::setw(40) << stage + " " + measure << std::right << std::fixed
                  << std::setprecision(3) << std::setw(10) << percentile(*values, 50.) << std::setw(10)
                  << percentile(*values, 95.) << '\n';
}

// Measures all stages in runs runs after warmUp warm-up runs and prints the results.
void benchmark(int runs, int warmUp)
{
    const std::string loadAtStart = loadAverage();
    const TrackingEnvironment& env = trackingEnvironment();
    const cl::Platform platform(env.device.getInfo<CL_DEVICE_PLATFORM>());
    std::cout << "platform: " << platform.getInfo<CL_PLATFORM_NAME>() << ", " << platform.getInfo<CL_PLATFORM_VERSION>()
              << "\ndevice: " << env.device.getInfo<CL_DEVICE_NAME>() << ", " << env.device.getInfo<CL_DEVICE_VERSION>()
              << ", " << env.device.getInfo<CL_DEVICE_OPENCL_C_VERSION>()
              << "\ndriver: " << env.device.getInfo<CL_DRIVER_VERSION>() << "\nload average at start: " << loadAtStart
              << '\n';

    const synthetic::Intrinsics camera = synthetic::Intrinsics::tum();
    const Intrinsics intrinsics = toKinfu(camera);
    const synthetic::Scene scene = synthetic::defaultScene();
    const Eigen::Isometry3d modelPose = toIsometry(synthetic::trajectory(2)[0]);
    const Eigen::Isometry3d truth = motion({1., -1., 0.5}, 1., {0.01, -0.005, 0.008});
    const HostMaps modelLevel0 =
        modelMaps(synthetic::render(scene, camera, modelPose.matrix().cast<float>()), intrinsics);
    const std::vector<std::uint16_t> raw = rawDepth(synthetic::withSensorNoise(
        synthetic::render(scene, camera, (modelPose * truth).matrix().cast<float>()).depth, 1));

    Stages profiled(env, cl::CommandQueue(env.context, env.device, CL_QUEUE_PROFILING_ENABLE), intrinsics, raw,
                    modelLevel0);
    Stages plain(env, cl::CommandQueue(env.context, env.device), intrinsics, raw, modelLevel0);
    StageSamples samples;
    IcpResults profiledResults{}, plainResults{};
    for (int i = -warmUp; i < runs; ++i) {
        StageSamples* measured = i >= 0 ? &samples : nullptr;
        profiledResults = run(profiled, true, measured);
        plainResults = run(plain, false, measured);
    }

    std::cout << intrinsics.width << " x " << intrinsics.height << ", " << runs << " runs after " << warmUp
              << " warm-up runs, ICP work-group size " << Icp::workGroupSize(env.icp, env.device) << '\n';
    print("ICP 4/5/10", profiledResults.all, truth);
    print("ICP 4/5/10 without profiling", plainResults.all, truth);
    print("ICP early exit", profiledResults.earlyExit, truth);
    print("ICP early exit without profiling", plainResults.earlyExit, truth);
    std::cout << std::left << std::setw(40) << "stage [ms]" << std::right << std::setw(10) << "median"
              << std::setw(10) << "p95" << '\n';
    report("current frame", samples.currentFrame);
    report("model pyramid", samples.modelPyramid);
    report("ICP 4/5/10", samples.icp);
    report("ICP early exit", samples.earlyExitIcp);
    std::cout << "load average at end: " << loadAverage() << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    const std::optional<int> runs = argc > 1 ? parseInt(argv[1]) : 100;
    const std::optional<int> warmUp = argc > 2 ? parseInt(argv[2]) : 10;
    if (argc > 3 || !runs || *runs < 1 || !warmUp || *warmUp < 0) {
        std::cerr << "usage: kinfu_tracking_benchmark [runs >= 1 [warm-up runs >= 0]]\n";
        return 1;
    }
    benchmark(*runs, *warmUp);
    return 0;
}
