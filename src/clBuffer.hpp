#ifndef CLBUFFER_HPP
#define CLBUFFER_HPP

#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif

#include <algorithm>
#include <cstring>
#include <iostream>

#include "OpenclFrame.hpp"
#include "helpers.hpp"

template<typename T>
struct clBuffer
{
    private:
        OpenclFrame& frame;
        size_t bufferSize;
        T* h_buffer;
        cl_mem d_buffer;

        //make non-copyable
        clBuffer(const clBuffer&);
        clBuffer& operator=(const clBuffer&);

        void createDeviceBuffer()
        {
            cl_int error = CL_SUCCESS;
            d_buffer = clCreateBuffer(frame.context, CL_MEM_READ_WRITE, sizeof(T) * bufferSize, NULL, &error);
            if (error != CL_SUCCESS)
            {
                delete[] h_buffer;
                checkOpenclCall(error, __FILE__, __LINE__);
            }
        }

    public:
        clBuffer(OpenclFrame& frame, size_t size) : frame(frame), bufferSize(size), h_buffer(new T[size]()), d_buffer(NULL)
        {
            createDeviceBuffer();
        }

        clBuffer(OpenclFrame& frame, size_t size, const T* data) : frame(frame), bufferSize(size), h_buffer(new T[size]), d_buffer(NULL)
        {
            createDeviceBuffer();
            std::memcpy(h_buffer, data, sizeof(T) * size);
            upload();
        }

        ~clBuffer()
        {
            delete[] h_buffer;
            // Destructors must not throw
            cl_int error = clReleaseMemObject(d_buffer);
            if (error != CL_SUCCESS)
                std::cerr << "clReleaseMemObject failed: " << error << std::endl;
        }

        void upload()
        {
            CHECK_OPENCL_CALL(clEnqueueWriteBuffer(frame.queue, d_buffer, CL_TRUE, 0, sizeof(T) * size(), h_buffer, 0, NULL, NULL));
        }

        void download()
        {
            CHECK_OPENCL_CALL(clEnqueueReadBuffer(frame.queue, d_buffer, CL_TRUE, 0, sizeof(T) * size(), h_buffer, 0, NULL, NULL));
        }

        size_t size() const
        {
            return bufferSize;
        }

        void memsetHost(int32_t value)
        {
            std::memset(h_buffer, value, size() * sizeof(T));
        }

        void fillHost(T value)
        {
            std::fill_n(h_buffer, size(), value);
        }

        T* hostBuffer()
        {
            return h_buffer;
        }

        cl_mem& deviceBuffer()
        {
            return d_buffer;
        }
};
#endif
