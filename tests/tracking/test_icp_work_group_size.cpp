// The choice of the ICP reduction's work-group size (detail::selectWorkGroupSize, used by
// Icp::buildProgram) on fake devices, including limits of the compiled kernel that no device at
// hand has.
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "icp_program.hpp"
#include "kinfu/icp.hpp"

namespace kinfu {
namespace {

struct Selection {
    std::optional<int> size;
    std::vector<int> built; // the sizes the program was built for, in order
};

// The selection up to maxWorkGroupSize on a fake device that runs work-groups of up to deviceLimit
// work-items and whose kernel, compiled for a size, supports kernelLimit(size) work-items.
Selection fakeSelection(int maxWorkGroupSize, int deviceLimit, const std::function<std::size_t(int)>& kernelLimit)
{
    Selection selection;
    selection.size = detail::selectWorkGroupSize(
        maxWorkGroupSize, [deviceLimit](int size) { return size <= deviceLimit; },
        [&](int size) {
            selection.built.push_back(size);
            return kernelLimit(size);
        });
    return selection;
}

std::size_t anySize(int /*size*/) { return 1024; }

TEST(IcpWorkGroupSize, IsTheLargestPowerOfTwoUpTo256)
{
    const Selection selection = fakeSelection(Icp::kMaxWorkGroupSize, 1024, anySize);
    EXPECT_EQ(selection.size, 256);
    EXPECT_EQ(selection.built, std::vector{256});
}

TEST(IcpWorkGroupSize, IsTheLargestPowerOfTwoUpToTheGivenLimit)
{
    const Selection selection = fakeSelection(200, 1024, anySize);
    EXPECT_EQ(selection.size, 128);
    EXPECT_EQ(selection.built, std::vector{128});
}

TEST(IcpWorkGroupSize, NeverBuildsSizesBeyondTheDeviceLimits)
{
    const Selection selection = fakeSelection(Icp::kMaxWorkGroupSize, 128, anySize);
    EXPECT_EQ(selection.size, 128);
    EXPECT_EQ(selection.built, std::vector{128});
}

// A kernel compiled for 256 work-items supports only 192 of them, e.g. for lack of registers.
TEST(IcpWorkGroupSize, IsHalvedWhileTheCompiledKernelSupportsFewerWorkItems)
{
    const auto kernelLimit = [](int size) -> std::size_t { return size == 256 ? 192u : 1024u; };
    const Selection selection = fakeSelection(Icp::kMaxWorkGroupSize, 1024, kernelLimit);
    EXPECT_EQ(selection.size, 128);
    EXPECT_EQ(selection.built, (std::vector{256, 128}));
}

TEST(IcpWorkGroupSize, IsNoneIfTheCompiledKernelSupportsNoSize)
{
    const auto kernelLimit = [](int /*size*/) -> std::size_t { return 48; };
    const Selection selection = fakeSelection(Icp::kMaxWorkGroupSize, 1024, kernelLimit);
    EXPECT_EQ(selection.size, std::nullopt);
    EXPECT_EQ(selection.built, (std::vector{256, 128, 64}));
}

TEST(IcpWorkGroupSize, IsNoneBelowTheMinimum)
{
    EXPECT_EQ(fakeSelection(Icp::kMaxWorkGroupSize, 32, anySize).size, std::nullopt);
    const Selection selection = fakeSelection(Icp::kMinWorkGroupSize / 2, 1024, anySize);
    EXPECT_EQ(selection.size, std::nullopt);
    EXPECT_TRUE(selection.built.empty());
}

} // namespace
} // namespace kinfu
