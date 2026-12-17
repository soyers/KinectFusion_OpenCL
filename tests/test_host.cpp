// Host side unit tests. They do not need an OpenCL device.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>

#include "depth_image.hpp"
#include "model_agreement.hpp"
#include "param_provider.hpp"
#include "planar_image.hpp"
#include "trajectory_evaluation.hpp"
#include "tum_dataset.hpp"
#include "tum_trajectory.hpp"

namespace kinfu::app::test {

namespace fs = std::filesystem;

namespace
{
const float kNaN = std::numeric_limits<float>::quiet_NaN();
}

// ------------------------------------------------------------------ depth images

TEST(DepthImage, IsValidDepth)
{
    EXPECT_TRUE(isValidDepth(1.f, 3.f));
    EXPECT_TRUE(isValidDepth(3.f, 3.f));
    EXPECT_FALSE(isValidDepth(0.01f, 3.f));
    EXPECT_FALSE(isValidDepth(0.f, 3.f));
    EXPECT_FALSE(isValidDepth(0.005f, 3.f));
    EXPECT_FALSE(isValidDepth(3.5f, 3.f));
    EXPECT_FALSE(isValidDepth(kNaN, 3.f));
}

TEST(DepthImage, MetricDepthIsNaNWhereTheDepthIsInvalid)
{
    // 1 / 1024 m per unit, so that the depths are exact: no measurement, less than 1 cm, 1.5 m, 3 m
    // (the maximum) and just beyond
    const cv::Mat raw = (cv::Mat_<std::uint16_t>(1, 5) << 0, 10, 1536, 3072, 3073);
    const cv::Mat depth = metricDepth(raw, 1024.f, 3.f);
    ASSERT_EQ(depth.type(), CV_32FC1);
    ASSERT_EQ(depth.size(), raw.size());
    EXPECT_TRUE(std::isnan(depth.at<float>(0, 0)));
    EXPECT_TRUE(std::isnan(depth.at<float>(0, 1)));
    EXPECT_EQ(depth.at<float>(0, 2), 1.5f);
    EXPECT_EQ(depth.at<float>(0, 3), 3.f);
    EXPECT_TRUE(std::isnan(depth.at<float>(0, 4)));

    EXPECT_THROW((void)metricDepth(cv::Mat(2, 2, CV_32FC1), 1024.f, 3.f), std::invalid_argument);
}

// ------------------------------------------------------------------ model agreement

TEST(ModelAgreement, ComparesTheValidMeasurementsWithThePrediction)
{
    // Invalid measurements (0, NaN, beyond the truncation) are ignored, measurements without a
    // prediction only reduce the coverage
    const cv::Mat measured = (cv::Mat_<float>(2, 3) << 1.f, 2.f, 0.f, kNaN, 3.5f, 2.5f);
    const cv::Mat predicted = (cv::Mat_<float>(2, 3) << 1.5f, kNaN, 1.f, 1.f, 1.f, 2.25f);
    const ModelAgreement agreement = modelAgreement(measured, predicted, 3.f);
    EXPECT_DOUBLE_EQ(agreement.coverage, 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(agreement.meanAbsDepthDiff, (0.5 + 0.25) / 2.0);

    const cv::Mat unobserved(2, 3, CV_32FC1, cv::Scalar(kNaN));
    const ModelAgreement none = modelAgreement(measured, unobserved, 3.f);
    EXPECT_EQ(none.coverage, 0.0);
    EXPECT_EQ(none.meanAbsDepthDiff, 0.0);

    EXPECT_THROW(modelAgreement(measured, cv::Mat(3, 2, CV_32FC1), 3.f), std::invalid_argument);
}

// ------------------------------------------------------------------ planar images

TEST(PlanarImage, InterleaveSwapsTheChannelOrder)
{
    // 5 x 7 pixels, planes in RGB order: red 0..34, green 100..134, blue 200..234
    std::vector<float> planes(5 * 7 * 3);
    for (size_t i = 0; i < planes.size(); ++i)
        planes[i] = static_cast<float>(i / 35 * 100 + i % 35);
    cv::Mat img(5, 7, CV_32FC3);
    interleave(img, planes.data());

    // Pixel (x 3, y 2) in BGR order
    EXPECT_EQ(img.at<cv::Vec3f>(2, 3), cv::Vec3f(217.f, 117.f, 17.f));
}

TEST(PlanarImage, InterleaveRejectsNonFloatImages)
{
    cv::Mat img(4, 4, CV_8UC1, cv::Scalar(1));
    std::vector<float> planes(16);
    EXPECT_THROW(interleave(img, planes.data()), std::invalid_argument);
}

// ------------------------------------------------------------------ TUM dataset

class TumDatasetTest : public ::testing::Test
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

    // The message of the error that reading the association file content throws
    std::string errorOf(const std::string& content)
    {
        writeAssoc(content);
        try
        {
            const TumDataset dataset(dir, "assoc.txt");
        }
        catch (const std::runtime_error& error)
        {
            return error.what();
        }
        return {};
    }
};

TEST_F(TumDatasetTest, ParsesFramesSkippingCommentsBlankLinesAndCRLF)
{
    // 90 degree rotation about z, quaternion given unnormalized (scaled by 2)
    const float q = 2.f * std::sqrt(0.5f);
    std::ostringstream ss;
    ss << "# timestamp tx ty tz qx qy qz qw ...\r\n"
       << "\r\n"
       << "   # indented comment\n"
       << "1.0 1 2 3 0 0 " << q << " " << q << " 1305031102.160407 depth/0.png 1.2 rgb/0.png\r\n"
       << "2.0  1 2 3 0 0 0 1\t2.1 depth/0.png 2.2 rgb/0.png   \n";
    writeAssoc(ss.str());

    // input folder without trailing slash
    const TumDataset dataset(dir.string(), "assoc.txt");
    ASSERT_EQ(dataset.size(), 2u);
    const TumFrame frame = dataset.frame(0);

    // The images as read, they are converted on the device
    ASSERT_EQ(frame.depth.type(), CV_16UC1);
    EXPECT_EQ(frame.depth.cols, 6);
    EXPECT_EQ(frame.depth.rows, 4);
    EXPECT_EQ(frame.depth.at<uint16_t>(1, 2), 10000);
    ASSERT_EQ(frame.bgr.type(), CV_8UC3);
    EXPECT_EQ(frame.bgr.at<cv::Vec3b>(1, 1), cv::Vec3b(255, 0, 51));
    EXPECT_EQ(frame.depthScale, 5000.f);

    const DepthFrameView view = frame.view();
    EXPECT_EQ(view.width, 6);
    EXPECT_EQ(view.height, 4);
    EXPECT_EQ(view.depthScale, 5000.f);
    ASSERT_EQ(view.depth.size(), 24u);
    EXPECT_EQ(view.depth[2 * 6 + 2], 5000);   // 1 m
    EXPECT_EQ(view.depth[1 * 6 + 2], 10000);  // 2 m
    EXPECT_EQ(view.depth[0], 0);              // no measurement
    ASSERT_EQ(view.bgr.size(), 72u);
    EXPECT_EQ(view.bgr[3 * 7], 255);
    EXPECT_EQ(view.bgr[3 * 7 + 2], 51);

    Eigen::Isometry3d expected = Eigen::Isometry3d::Identity();
    expected.linear() << 0, -1, 0,
                         1, 0, 0,
                         0, 0, 1;
    expected.translation() << 1, 2, 3;
    EXPECT_TRUE(frame.T_world_camera.isApprox(expected, 1e-6)) << frame.T_world_camera.matrix();
    EXPECT_EQ(frame.depthTimestamp, "1305031102.160407");

    EXPECT_EQ(dataset.frame(1).depthTimestamp, "2.1");
}

TEST_F(TumDatasetTest, RejectsMalformedLines)
{
    const std::string path = (dir / "assoc.txt").string();
    EXPECT_EQ(errorOf("1.0 0 0 0 0 0 0 1 1.1 depth/0.png 1.2 rgb/0.png\n"
                      "# comment\n"
                      "2.0 0 0 0 0 0 0 1 2.1 depth/0.png\n"),
              "Malformed line 3 of " + path + ": expected 12 fields, found 10");
    EXPECT_EQ(errorOf("1.0 0 0 0.5x 0 0 0 1 1.1 depth/0.png 1.2 rgb/0.png\n"),
              "Malformed line 1 of " + path + ": \"0.5x\" is not a number");
    EXPECT_EQ(errorOf("1.0 0 0 0 0 0 0 0 1.1 depth/0.png 1.2 rgb/0.png\n"),
              "Malformed line 1 of " + path + ": the rotation quaternion is zero");
    // from_chars also reads infinities and NaN, which are not coordinates of a pose
    EXPECT_EQ(errorOf("1.0 0 inf 0 0 0 0 1 1.1 depth/0.png 1.2 rgb/0.png\n"),
              "Malformed line 1 of " + path + ": \"inf\" is not a finite number");
    EXPECT_EQ(errorOf("1.0 0 0 0 0 -nan 0 1 1.1 depth/0.png 1.2 rgb/0.png\n"),
              "Malformed line 1 of " + path + ": \"-nan\" is not a finite number");
    EXPECT_EQ(errorOf("1.0 0 0 0 0 0 0 infinity 1.1 depth/0.png 1.2 rgb/0.png\n"),
              "Malformed line 1 of " + path + ": \"infinity\" is not a finite number");
    EXPECT_EQ(errorOf("1.0 0 0 0 1e200 0 0 1e200 1.1 depth/0.png 1.2 rgb/0.png\n"),
              "Malformed line 1 of " + path + ": the rotation quaternion is too long to be normalized");
    // A long quaternion whose squared norm does not overflow: the rotation by 90 degrees about z
    writeAssoc("1.0 0 0 0 0 0 1e150 1e150 1.1 depth/0.png 1.2 rgb/0.png\n");
    Eigen::Matrix3d expected;
    expected << 0., -1., 0., 1., 0., 0., 0., 0., 1.;
    const Eigen::Matrix3d rotation = TumDataset(dir, "assoc.txt").frame(0).T_world_camera.linear();
    EXPECT_TRUE(rotation.isApprox(expected, 1e-12)) << rotation;
}

TEST_F(TumDatasetTest, RejectsMissingImagesAndFramesBeyondTheEnd)
{
    writeAssoc("1.0 0 0 0 0 0 0 1 1.1 depth/0.png 1.2 rgb/0.png\n"
               "2.0 0 0 0 0 0 0 1 2.1 depth/missing.png 2.2 rgb/0.png\n"
               "3.0 0 0 0 0 0 0 1 3.1 rgb/0.png 3.2 rgb/0.png\n");
    const TumDataset dataset(dir.string() + "/", "assoc.txt");
    ASSERT_EQ(dataset.size(), 3u);
    EXPECT_NO_THROW((void)dataset.frame(0));
    EXPECT_THROW((void)dataset.frame(1), std::runtime_error);   // missing image
    EXPECT_THROW((void)dataset.frame(2), std::runtime_error);   // not a 16-bit depth image
    EXPECT_THROW((void)dataset.frame(3), std::out_of_range);
}

TEST_F(TumDatasetTest, ReadsAbsoluteAssociationPath)
{
    // Pinned frame sets are association files outside the dataset directory
    fs::create_directories(dir / "frame_sets");
    std::ofstream(dir / "frame_sets/assoc.txt") << "1.0 0 0 0 0 0 0 1 1.1 depth/0.png 1.2 rgb/0.png\n";

    const TumDataset dataset(dir.string(), (dir / "frame_sets/assoc.txt").string());
    ASSERT_EQ(dataset.size(), 1u);
    EXPECT_NO_THROW((void)dataset.frame(0));
}

TEST(TumDataset, MissingAssociationFileThrows)
{
    EXPECT_THROW(TumDataset("/nonexistent/dir", "assoc.txt"), std::runtime_error);
}

// ------------------------------------------------------------------ trajectory

TEST(TumTrajectoryWriter, WritesPosesThatAreReadBackExactly)
{
    const fs::path path = fs::temp_directory_path() / ("kinfu_trajectory_" + std::to_string(::getpid()) + ".txt");
    Eigen::Isometry3d first = Eigen::Isometry3d::Identity();
    first.translation() << 0.1, -2.0 / 3.0, 1e-17;
    Eigen::Isometry3d second = Eigen::Isometry3d::Identity();
    second.linear() = Eigen::AngleAxisd(0.3, Eigen::Vector3d(1., 2., -0.5).normalized()).toRotationMatrix();
    second.translation() << -1.25, 1.0 / 3.0, 2.5;

    TumTrajectoryWriter writer(path);
    writer.write("1305031102.175304", first);
    writer.write("1305031102.211214", second);
    writer.close();

    const std::vector<trajectory_evaluation::StampedPose> poses = trajectory_evaluation::readTrajectory(path.string());
    fs::remove(path);
    ASSERT_EQ(poses.size(), 2u);
    EXPECT_EQ(poses[0].timestamp, 1305031102.175304);
    EXPECT_EQ(poses[1].timestamp, 1305031102.211214);
    EXPECT_EQ(poses[0].pose.translation(), first.translation());
    EXPECT_EQ(poses[0].pose.linear(), first.linear());
    EXPECT_EQ(poses[1].pose.translation(), second.translation());
    // Through a quaternion
    EXPECT_LT((poses[1].pose.linear() - second.linear()).cwiseAbs().maxCoeff(), 1e-15);
}

TEST(TumTrajectoryWriter, FailsIfTheFileCannotBeCreated)
{
    EXPECT_THROW(TumTrajectoryWriter("/nonexistent/dir/trajectory.txt"), std::runtime_error);
}

// ------------------------------------------------------------------ parameters

namespace
{
paramProvider parse(std::vector<std::string> args)
{
    args.insert(args.begin(), "kinect_fusion");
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
    EXPECT_TRUE(p.openclDevice().empty());
}

TEST(Parameters, ParsesOptions)
{
    paramProvider p = parse({"--input", "/data/seq", "--filename", "other.txt", "--volume-res", "64",
                             "--use-icp", "0", "--headless", "--max-frames", "5", "--slices-dir", "",
                             "--trajectory", "/out/trajectory.txt", "--opencl-device", "Ryzen"});
    EXPECT_EQ(p.inputPath(), "/data/seq");
    EXPECT_EQ(p.assocFilename(), "other.txt");
    EXPECT_EQ(p.volumeRes(), 64u);
    EXPECT_FALSE(p.isUseICP());
    EXPECT_TRUE(p.isHeadless());
    EXPECT_EQ(p.maxFrames(), 5u);
    EXPECT_TRUE(p.slicesDir().empty());
    EXPECT_EQ(p.trajectoryPath(), "/out/trajectory.txt");
    EXPECT_EQ(p.openclDevice(), "Ryzen");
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

} // namespace kinfu::app::test
