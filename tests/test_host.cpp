// Host side unit tests. They do not need an OpenCL device.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>

#include "helpers.hpp"
#include "math.hpp"
#include "paramProvider.hpp"
#include "rgbdBenchTUM.hpp"

namespace fs = std::filesystem;

namespace
{
const float kNaN = std::numeric_limits<float>::quiet_NaN();
}

// ------------------------------------------------------------------ math helpers

TEST(HostMath, SignHandlesNegativeZeroAndPositive)
{
    EXPECT_EQ(sign(-2.5f), -1.f);
    EXPECT_EQ(sign(0.f), 0.f);
    EXPECT_EQ(sign(3.f), 1.f);
}

TEST(HostMath, TruncateDerivativeKeepsSign)
{
    EXPECT_FLOAT_EQ(truncateDerivative(0.5f, 0.3f), 0.3f);
    EXPECT_FLOAT_EQ(truncateDerivative(-0.5f, 0.3f), -0.3f);
    EXPECT_FLOAT_EQ(truncateDerivative(-0.1f, 0.3f), -0.1f);
}

TEST(HostMath, IsValidDepth)
{
    EXPECT_TRUE(isValidDepth(1.f, 3.f));
    EXPECT_FALSE(isValidDepth(0.f, 3.f));
    EXPECT_FALSE(isValidDepth(0.005f, 3.f));
    EXPECT_FALSE(isValidDepth(3.5f, 3.f));
    EXPECT_FALSE(isValidDepth(kNaN, 3.f));
}

TEST(HostMath, VoxelGlobalConversionRoundTrip)
{
    const cl_float3 p = {{0.3f, -0.7f, 1.1f}};
    const cl_float3 voxel = convertGlobalVoxel(p, 128, 3.f);
    const cl_float3 back = convertVoxelGlobal(voxel, 128, 3.f);
    EXPECT_NEAR(back.s[0], p.s[0], 1e-5f);
    EXPECT_NEAR(back.s[1], p.s[1], 1e-5f);
    EXPECT_NEAR(back.s[2], p.s[2], 1e-5f);
    // the volume is centered at the origin
    const cl_float3 center = convertGlobalVoxel(cl_float3{{0.f, 0.f, 0.f}}, 128, 3.f);
    EXPECT_FLOAT_EQ(center.s[0], 64.f);
}

TEST(HostMath, VoxelCoordsFloorNegativePositionsOnAllAxes)
{
    // volume size 2 m with 20 voxels: -1.05 m is half a voxel outside the volume
    const cl_int3 c = getVoxelCoords(cl_float3{{-1.05f, -1.05f, -1.05f}}, 20, 2.f);
    EXPECT_EQ(c.s[0], -1);
    EXPECT_EQ(c.s[1], -1);
    EXPECT_EQ(c.s[2], -1);
    const cl_int3 inside = getVoxelCoords(cl_float3{{0.01f, -0.01f, 0.95f}}, 20, 2.f);
    EXPECT_EQ(inside.s[0], 10);
    EXPECT_EQ(inside.s[1], 9);
    EXPECT_EQ(inside.s[2], 19);
}

TEST(HostMath, MatrixVectorProductIgnoresUnusedComponent)
{
    // cl_float3 is a cl_float4 on the host, the w component must not leak into 3D math
    float3x3 m = convertEigen(Eigen::Matrix3f(Eigen::Matrix3f::Identity() * 2.f));
    cl_float3 v = {{1.f, 2.f, 3.f}};
    v.s[3] = kNaN;
    const cl_float3 r = m * v;
    EXPECT_FLOAT_EQ(r.s[0], 2.f);
    EXPECT_FLOAT_EQ(r.s[1], 4.f);
    EXPECT_FLOAT_EQ(r.s[2], 6.f);

    cl_float3 u = {{3.f, 0.f, 4.f}};
    u.s[3] = 100.f;
    EXPECT_FLOAT_EQ(length(u), 5.f);
    const cl_float3 n = normalize(u);
    EXPECT_FLOAT_EQ(n.s[0], 0.6f);
    EXPECT_FLOAT_EQ(n.s[2], 0.8f);
}

TEST(HostMath, ProjectPointWithIntrinsics)
{
    Eigen::Matrix3f k;
    k << 500.f, 0.f, 320.f,
         0.f, 400.f, 240.f,
         0.f, 0.f, 1.f;
    cl_float3 v = {{0.2f, -0.1f, 2.f}};
    v.s[3] = 12345.f;
    const cl_float2 p = projectPoint(v, convertEigen(k));
    EXPECT_FLOAT_EQ(p.s[0], 320.f + 500.f * 0.1f);
    EXPECT_FLOAT_EQ(p.s[1], 240.f - 400.f * 0.05f);
}

TEST(HostMath, Matrix4ConversionRoundTrip)
{
    Eigen::Matrix4f m;
    m << 1, 2, 3, 4,
         5, 6, 7, 8,
         9, 10, 11, 12,
         13, 14, 15, 16;
    EXPECT_TRUE(convertEigen(convertEigen(m)).isApprox(m));
}

TEST(HostMath, CentroidIgnoresInvalidVerticesAndHandlesEmptyMaps)
{
    const cl_uint w = 2, h = 2;
    // planes: x x x x | y y y y | z z z z
    std::vector<float> vertices = {
        1.f, 3.f, kNaN, 0.f,
        2.f, 4.f, kNaN, 0.f,
        5.f, 7.f, kNaN, kNaN,
    };
    const cl_float3 c = calculateCentroid(vertices.data(), w, h);
    EXPECT_FLOAT_EQ(c.s[0], 2.f);
    EXPECT_FLOAT_EQ(c.s[1], 3.f);
    EXPECT_FLOAT_EQ(c.s[2], 6.f);

    std::vector<float> invalid(w * h * 3, kNaN);
    const cl_float3 origin = calculateCentroid(invalid.data(), w, h);
    EXPECT_FALSE(std::isnan(origin.s[0]) || std::isnan(origin.s[1]) || std::isnan(origin.s[2]));
    EXPECT_EQ(origin.s[0], 0.f);
}

TEST(HostImages, LayerAndInterleaveAreInverseAndSwapChannelOrder)
{
    cv::Mat img(5, 7, CV_32FC3);
    cv::randu(img, cv::Scalar::all(0.f), cv::Scalar::all(1.f));
    std::vector<cl_float> planes(img.total() * 3);
    layer(planes.data(), img);

    // BGR pixel -> planes in RGB order
    const cv::Vec3f px = img.at<cv::Vec3f>(2, 3);
    const size_t pos = 3 + 7 * 2;
    EXPECT_EQ(planes[pos], px[2]);
    EXPECT_EQ(planes[pos + img.total()], px[1]);
    EXPECT_EQ(planes[pos + 2 * img.total()], px[0]);

    cv::Mat back(5, 7, CV_32FC3);
    interleave(back, planes.data());
    EXPECT_EQ(cv::norm(img, back, cv::NORM_INF), 0.0);
}

TEST(HostImages, LayerRejectsNonFloatImages)
{
    cv::Mat img(4, 4, CV_8UC1, cv::Scalar(1));
    std::vector<cl_float> planes(16);
    EXPECT_THROW(layer(planes.data(), img), std::invalid_argument);
}

// ------------------------------------------------------------------ TUM dataset reader

class TumReaderTest : public ::testing::Test
{
protected:
    fs::path dir;

    void SetUp() override
    {
        dir = fs::temp_directory_path() / ("kinfu_tum_" + std::to_string(::getpid()) + "_" +
              ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::create_directories(dir / "depth");
        fs::create_directories(dir / "rgb");

        cv::Mat depth(4, 6, CV_16UC1, cv::Scalar(5000));   // 1 m
        depth.at<uint16_t>(0, 0) = 0;                      // invalid
        depth.at<uint16_t>(1, 2) = 10000;                  // 2 m
        ASSERT_TRUE(cv::imwrite((dir / "depth/0.png").string(), depth));
        cv::Mat color(4, 6, CV_8UC3, cv::Scalar(255, 0, 51));   // BGR
        ASSERT_TRUE(cv::imwrite((dir / "rgb/0.png").string(), color));
    }

    void TearDown() override
    {
        fs::remove_all(dir);
    }

    void writeAssoc(const std::string& content)
    {
        std::ofstream f(dir / "assoc.txt", std::ios::binary);
        f << content;
    }
};

TEST_F(TumReaderTest, ParsesFramesSkippingCommentsBlankLinesAndCRLF)
{
    // 90 degree rotation about z, quaternion given unnormalized (scaled by 2)
    const float q = 2.f * std::sqrt(0.5f);
    std::ostringstream ss;
    ss << "# timestamp tx ty tz qx qy qz qw ...\r\n"
       << "\r\n"
       << "1.0 1 2 3 0 0 " << q << " " << q << " 1305031102.160407 depth/0.png 1.2 rgb/0.png\r\n"
       << "2.0  1 2 3 0 0 0 1 2.1 depth/0.png 2.2 rgb/0.png   \n";
    writeAssoc(ss.str());

    // input folder without trailing slash
    rgbdBenchTUM reader(dir.string(), "assoc.txt");
    ASSERT_EQ(reader.size(), 2u);
    ASSERT_TRUE(reader.fetchData(0));

    const cv::Mat d = reader.currentDepth();
    ASSERT_EQ(d.type(), CV_32FC1);
    EXPECT_EQ(d.cols, 6);
    EXPECT_EQ(d.rows, 4);
    EXPECT_FLOAT_EQ(d.at<float>(2, 2), 1.f);
    EXPECT_FLOAT_EQ(d.at<float>(1, 2), 2.f);
    EXPECT_FLOAT_EQ(d.at<float>(0, 0), 0.f);

    const cv::Mat c = reader.currentColor();
    ASSERT_EQ(c.type(), CV_32FC3);
    const cv::Vec3f px = c.at<cv::Vec3f>(1, 1);
    EXPECT_FLOAT_EQ(px[0], 1.f);
    EXPECT_NEAR(px[2], 0.2f, 1e-6f);

    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected.topLeftCorner<3, 3>() << 0, -1, 0,
                                      1, 0, 0,
                                      0, 0, 1;
    expected.topRightCorner<3, 1>() << 1, 2, 3;
    EXPECT_TRUE(reader.currentPos().isApprox(expected, 1e-5f)) << reader.currentPos();
    EXPECT_EQ(reader.currentDepthTimestamp(), "1305031102.160407");

    ASSERT_TRUE(reader.fetchData(1));
    EXPECT_EQ(reader.currentLine(), 1u);
    EXPECT_EQ(reader.currentDepthTimestamp(), "2.1");
}

TEST_F(TumReaderTest, RejectsInvalidAccess)
{
    writeAssoc("1.0 0 0 0 0 0 0 1 1.1 depth/0.png 1.2 rgb/0.png\n"
               "2.0 0 0 0 0 0 0 1 2.1 depth/0.png\n"
               "3.0 0 0 0 0 0 0 1 3.1 depth/missing.png 3.2 rgb/0.png\n");
    rgbdBenchTUM reader(dir.string() + "/", "assoc.txt");
    ASSERT_EQ(reader.size(), 3u);
    EXPECT_THROW(reader.currentDepth(), std::logic_error);   // nothing loaded yet
    EXPECT_THROW(reader.currentDepthTimestamp(), std::logic_error);
    EXPECT_THROW(reader.fetchData(1), std::runtime_error);   // malformed line
    EXPECT_THROW(reader.fetchData(2), std::runtime_error);   // missing image
    EXPECT_THROW(reader.fetchData(3), std::out_of_range);    // out of range
}

TEST_F(TumReaderTest, ReadsAbsoluteAssociationPath)
{
    // Pinned frame sets are association files outside the dataset directory
    fs::create_directories(dir / "frame_sets");
    std::ofstream(dir / "frame_sets/assoc.txt") << "1.0 0 0 0 0 0 0 1 1.1 depth/0.png 1.2 rgb/0.png\n";

    rgbdBenchTUM reader(dir.string(), (dir / "frame_sets/assoc.txt").string());
    ASSERT_EQ(reader.size(), 1u);
    EXPECT_TRUE(reader.fetchData(0));
}

TEST(TumReader, MissingAssociationFileThrows)
{
    EXPECT_THROW(rgbdBenchTUM("/nonexistent/dir", "assoc.txt"), std::runtime_error);
}

// ------------------------------------------------------------------ parameters

namespace
{
paramProvider parse(std::vector<std::string> args)
{
    args.insert(args.begin(), "KinectFusion_OpenCL");
    std::vector<const char*> argv;
    for (const std::string& a : args) argv.push_back(a.c_str());
    return paramProvider((int)argv.size(), argv.data());
}
}

TEST(Parameters, Defaults)
{
    paramProvider p = parse({});
    EXPECT_EQ(p.assocFilename(), "rgbd_assoc_poses.txt");
    EXPECT_EQ(p.volumeRes(), 256u);
    EXPECT_FLOAT_EQ(p.tsdfMaxWeight(), 128.f);
    EXPECT_TRUE(p.isUseICP());
    EXPECT_FALSE(p.isHeadless());
    EXPECT_EQ(p.maxFrames(), 0u);
    EXPECT_TRUE(p.trajectoryPath().empty());
}

TEST(Parameters, ParsesOptions)
{
    paramProvider p = parse({"--input", "/data/seq", "--filename", "other.txt", "--volume-res", "64",
                             "--use-icp", "0", "--headless", "--max-frames", "5", "--slices-dir", "",
                             "--trajectory", "/out/trajectory.txt"});
    EXPECT_EQ(p.inputPath(), "/data/seq");
    EXPECT_EQ(p.assocFilename(), "other.txt");
    EXPECT_EQ(p.volumeRes(), 64u);
    EXPECT_FALSE(p.isUseICP());
    EXPECT_TRUE(p.isHeadless());
    EXPECT_EQ(p.maxFrames(), 5u);
    EXPECT_TRUE(p.slicesDir().empty());
    EXPECT_EQ(p.trajectoryPath(), "/out/trajectory.txt");
}

TEST(Parameters, HelpIsReportedSeparately)
{
    EXPECT_THROW(parse({"--help"}), helpCalled);
}

TEST(Parameters, RejectsInvalidValues)
{
    EXPECT_THROW(parse({"--volume-res", "0"}), std::invalid_argument);
    EXPECT_THROW(parse({"--volume-res", "4096"}), std::invalid_argument);
    EXPECT_THROW(parse({"--volume-size", "-1"}), std::invalid_argument);
    EXPECT_THROW(parse({"--tsdf-max-trunc", "0"}), std::invalid_argument);
    EXPECT_THROW(parse({"--tsdf-max-weight", "0"}), std::invalid_argument);
    EXPECT_THROW(parse({"--unknown-option"}), boost::program_options::error);
}
