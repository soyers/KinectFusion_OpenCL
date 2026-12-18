#pragma once

#include <chrono>

#include <CL/opencl.hpp>

namespace kinfu::gpu {

// Measures the wall-clock time of host code together with the device work that it enqueues: start()
// and elapsedMilliseconds() first wait until the queue has finished all commands enqueued so far.
// (std::clock would measure the CPU time of the process, which does not advance while it waits for
// the device.)
class Stopwatch {
public:
    explicit Stopwatch(cl::CommandQueue queue);

    void start();
    // Time since start() [ms]
    [[nodiscard]] double elapsedMilliseconds() const;

private:
    cl::CommandQueue queue_;
    std::chrono::steady_clock::time_point start_;
};

} // namespace kinfu::gpu
