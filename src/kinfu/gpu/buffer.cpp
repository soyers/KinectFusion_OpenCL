#include "kinfu/gpu/buffer.hpp"

#include <stdexcept>
#include <string>

namespace kinfu::gpu {
namespace {

std::string mebibytes(std::size_t bytes)
{
    constexpr std::size_t kMebibyte = std::size_t{1} << 20;
    return std::to_string((bytes + kMebibyte - 1) / kMebibyte) + " MiB";
}

} // namespace

cl::Buffer createBuffer(const cl::Context& context, cl_mem_flags flags, std::size_t bytes, std::string_view what)
try {
    for (const cl::Device& device : context.getInfo<CL_CONTEXT_DEVICES>()) {
        const auto maxBytes = static_cast<std::size_t>(device.getInfo<CL_DEVICE_MAX_MEM_ALLOC_SIZE>());
        if (bytes > maxBytes)
            throw Error(std::string(what) + " needs " + mebibytes(bytes) + ", but " + device.getInfo<CL_DEVICE_NAME>() +
                            " allocates at most " + mebibytes(maxBytes) + " at once (CL_DEVICE_MAX_MEM_ALLOC_SIZE)",
                        CL_INVALID_BUFFER_SIZE);
    }
    return cl::Buffer(context, flags, bytes);
} catch (const cl::Error& error) {
    rethrow("allocating " + std::string(what), error);
}

void requireSize(const cl::Buffer& buffer, std::size_t bytes, std::string_view what)
try {
    const std::size_t actual = buffer.getInfo<CL_MEM_SIZE>();
    if (actual != bytes)
        throw std::invalid_argument(std::string(what) + " has " + std::to_string(actual) + " bytes instead of " +
                                    std::to_string(bytes));
} catch (const cl::Error& error) {
    rethrow("querying the size of " + std::string(what), error);
}

} // namespace kinfu::gpu
