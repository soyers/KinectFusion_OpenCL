#pragma once

#include <cstddef>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

#include <CL/opencl.hpp>

#include "kinfu/gpu/error.hpp"

namespace kinfu::gpu {

// A buffer of bytes bytes. Throws Error if a device of context cannot allocate a buffer of that size
// (CL_DEVICE_MAX_MEM_ALLOC_SIZE): OpenCL implementations may create it and fail only when it is
// used. what names the buffer in the messages.
[[nodiscard]] cl::Buffer createBuffer(const cl::Context& context, cl_mem_flags flags, std::size_t bytes,
                                      std::string_view what);

// Throws std::invalid_argument unless buffer has bytes bytes. what names the buffer in the message.
void requireSize(const cl::Buffer& buffer, std::size_t bytes, std::string_view what);

// Copies source into buffer, which must have the same size. Returns when the copy is done, so
// source need not outlive the call.
template <typename T>
void upload(const cl::CommandQueue& queue, const cl::Buffer& buffer, std::span<const T> source)
{
    requireSize(buffer, source.size_bytes(), "the buffer to upload to");
    try {
        queue.enqueueWriteBuffer(buffer, CL_TRUE, 0, source.size_bytes(), source.data());
    } catch (const cl::Error& error) {
        rethrow("uploading a buffer", error);
    }
}

// Copies buffer into destination, which must have the same size, once the commands enqueued before
// are done.
template <typename T>
void download(const cl::CommandQueue& queue, const cl::Buffer& buffer, std::span<T> destination)
{
    requireSize(buffer, destination.size_bytes(), "the buffer to download");
    try {
        queue.enqueueReadBuffer(buffer, CL_TRUE, 0, destination.size_bytes(), destination.data());
    } catch (const cl::Error& error) {
        rethrow("downloading a buffer", error);
    }
}

// The content of buffer as values of type T, once the commands enqueued before are done.
template <typename T>
[[nodiscard]] std::vector<T> download(const cl::CommandQueue& queue, const cl::Buffer& buffer)
{
    std::vector<T> values;
    try {
        values.resize(buffer.getInfo<CL_MEM_SIZE>() / sizeof(T));
    } catch (const cl::Error& error) {
        rethrow("downloading a buffer", error);
    }
    download(queue, buffer, std::span<T>(values));
    return values;
}

// count values of type T of buffer from the value first on, once the commands enqueued before are done.
template <typename T>
[[nodiscard]] std::vector<T> download(const cl::CommandQueue& queue, const cl::Buffer& buffer, std::size_t first,
                                      std::size_t count)
{
    std::vector<T> values(count);
    try {
        queue.enqueueReadBuffer(buffer, CL_TRUE, first * sizeof(T), count * sizeof(T), values.data());
    } catch (const cl::Error& error) {
        rethrow("downloading a part of a buffer", error);
    }
    return values;
}

// A part of a buffer, from the value first on. The buffer must outlive it.
struct BufferPart {
    const cl::Buffer& buffer;
    std::size_t first;
};

// count values of type T of each part, once the commands enqueued before are done. Waits once for all of them, which
// is faster than to wait for each.
template <typename T>
[[nodiscard]] std::vector<std::vector<T>> downloadParts(const cl::CommandQueue& queue,
                                                        std::initializer_list<BufferPart> parts, std::size_t count)
{
    std::vector<std::vector<T>> values(parts.size(), std::vector<T>(count));
    try {
        auto destination = values.begin();
        for (const BufferPart& part : parts)
            queue.enqueueReadBuffer(part.buffer, CL_FALSE, part.first * sizeof(T), count * sizeof(T),
                                    (destination++)->data());
        queue.finish();
    } catch (const cl::Error& error) {
        // The reads enqueued before the error still write to values
        clFinish(queue());
        rethrow("downloading parts of buffers", error);
    }
    return values;
}

} // namespace kinfu::gpu
