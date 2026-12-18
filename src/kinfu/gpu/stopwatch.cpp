#include "kinfu/gpu/stopwatch.hpp"

#include <utility>

#include "kinfu/gpu/error.hpp"

namespace kinfu::gpu {

Stopwatch::Stopwatch(cl::CommandQueue queue) : queue_(std::move(queue)) {}

void Stopwatch::start()
try {
    queue_.finish();
    start_ = std::chrono::steady_clock::now();
} catch (const cl::Error& error) {
    rethrow("waiting for the device", error);
}

double Stopwatch::elapsedMilliseconds() const
try {
    queue_.finish();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
} catch (const cl::Error& error) {
    rethrow("waiting for the device", error);
}

} // namespace kinfu::gpu
