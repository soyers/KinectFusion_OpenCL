#ifndef TIMER_HPP
#define TIMER_HPP

#include <chrono>

#include "OpenclFrame.hpp"
#include "helpers.hpp"

#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif

// Measures wall clock time including all OpenCL work enqueued before start() and end().
// clock() must not be used here: it measures the CPU time of the process, which does not
// advance while the host thread waits for the device in clFinish.
class timer
{
    private:
        typedef std::chrono::steady_clock clock_type;
        clock_type::time_point startTime, endTime;
        OpenclFrame& frame;
    public:
        timer(OpenclFrame& clFrame) : startTime(), endTime(), frame(clFrame) {}
        void start()
        {
            CHECK_OPENCL_CALL(clFinish(frame.queue));
            startTime = clock_type::now();
        }

        void end()
        {
            CHECK_OPENCL_CALL(clFinish(frame.queue));
            endTime = clock_type::now();
        }

        // Elapsed time in seconds
        float measurement() const
        {
            return std::chrono::duration<float>(endTime - startTime).count();
        }
};

#endif
