// Host side unit tests. They do not need an OpenCL device.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>

#include "depth_image.hpp"
#include "model_agreement.hpp"
#include "options.hpp"
#include "planar_image.hpp"
#include "trajectory_evaluation.hpp"
#include "tum_dataset.hpp"
#include "tum_trajectory.hpp"
#include "volume_slices.hpp"

namespace kinfu::app::test {

namespace fs = std::filesystem;

namespace {
const float kNaN = std::numeric_limits<float>::quiet_NaN();
}

// ------------------------------------------------------------------ depth images

TEST(DepthRange, ContainsTheDepthsAboveItsMinimumUpToItsMaximum)
{
    const DepthRange range;
    EXPECT_TRUE(range.contains(1.f));
    EXPECT_TRUE(range.contains(3.f));
    EXPECT_TRUE(range.contains(0.0101f));
    EXPECT_FALSE(range.contains(0.01f));
    EXPECT_FALSE(range.contains(0.f));
    EXPECT_FALSE(range.contains(0.005f));
    EXPECT_FALSE(range.contains(3.5f));
    EXPECT_FALSE(range.contains(kNaN));

    const DepthRange near{0.f, 0.5f};
    EXPECT_TRUE(near.contains(0.001f));
    EXPECT_FALSE(near.contains(0.f));
    EXPECT_FALSE(near.contains(1.f));
}

TEST(DepthImage, MetricDepthIsNaNWhereTheDepthIsInvalid)
{
    // 1 / 1024 m per unit, so that the depths are exact: no measurement, less than 1 cm, 1.5 m, 3 m
    // (the maximum) and just beyond
    const cv::Mat raw = (cv::Mat_<std::uint16_t>(1, 5) << 0, 10, 1536, 3072, 3073);
    const cv::Mat depth = metricDepth(raw, 1024.f, {.max = 3.f});
    ASSERT_EQ(depth.type(), CV_32FC1);
    ASSERT_EQ(depth.size(), raw.size());
    EXPECT_TRUE(std::isnan(depth.at<float>(0, 0)));
    EXPECT_TRUE(std::isnan(depth.at<float>(0, 1)));
    EXPECT_EQ(depth.at<float>(0, 2), 1.5f);
    EXPECT_EQ(depth.at<float>(0, 3), 3.f);
    EXPECT_TRUE(std::isnan(depth.at<float>(0, 4)));

    EXPECT_TRUE(std::isnan(metricDepth(raw, 1024.f, {.min = 1.5f, .max = 3.f}).at<float>(0, 2)));

    EXPECT_THROW((void)metricDepth(cv::Mat(2, 2, CV_32FC1), 1024.f, {}), std::invalid_argument);
}

// ------------------------------------------------------------------ model agreement

TEST(ModelAgreement, ComparesTheValidMeasurementsWithThePrediction)
{
    // Invalid measurements (NaN) are ignored, measurements without a prediction only reduce the
    // coverage
    const cv::Mat measured = (cv::Mat_<float>(2, 3) << 1.f, 2.f, kNaN, kNaN, kNaN, 2.5f);
    const cv::Mat predicted = (cv::Mat_<float>(2, 3) << 1.5f, kNaN, 1.f, kNaN, 1.f, 2.25f);
    const ModelAgreement agreement = modelAgreement(measured, predicted);
    EXPECT_DOUBLE_EQ(agreement.coverage, 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(agreement.meanAbsDepthDiff, (0.5 + 0.25) / 2.0);

    const cv::Mat unobserved(2, 3, CV_32FC1, cv::Scalar(kNaN));
    const ModelAgreement none = modelAgreement(measured, unobserved);
    EXPECT_EQ(none.coverage, 0.0);
    EXPECT_EQ(none.meanAbsDepthDiff, 0.0);

    EXPECT_THROW(modelAgreement(measured, cv::Mat(3, 2, CV_32FC1)), std::invalid_argument);
}

// ------------------------------------------------------------------ planar images

TEST(PlanarImage, InterleaveSwapsTheChannelOrder)
{
    // 5 x 7 pixels, planes in RGB order: red 0..34, green 100..134, blue 200..234
    std::vector<float> planes(5 * 7 * 3);
    for (size_t i = 0; i < planes.size(); ++i)
        planes[i] = static_cast<float>(i / 35 * 100 + i % 35);
    cv::Mat img(5, 7, CV_32FC3);
    interleave(img, planes);

    // Pixel (x 3, y 2) in BGR order
    EXPECT_EQ(img.at<cv::Vec3f>(2, 3), cv::Vec3f(217.f, 117.f, 17.f));
}

TEST(PlanarImage, InterleaveRejectsNonFloatImages)
{
    cv::Mat img(4, 4, CV_8UC1, cv::Scalar(1));
    std::vector<float> planes(16);
    EXPECT_THROW(interleave(img, planes), std::invalid_argument);
}

TEST(PlanarImage, InterleaveRejectsPlanesOfAnotherSize)
{
    cv::Mat img(4, 4, CV_32FC3);
    const std::vector<float> planes(3 * 16 + 1);
    EXPECT_THROW(interleave(img, std::span(planes).first(3 * 16 - 1)), std::invalid_argument);
    EXPECT_THROW(interleave(img, planes), std::invalid_argument);
    EXPECT_NO_THROW(interleave(img, std::span(planes).first(3 * 16)));
}

TEST(PlanarImage, ValidRangeIgnoresNaN)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const ValueRange range = validRange(std::vector<float>{nan, 2.f, -1.f, nan, 0.5f});
    EXPECT_EQ(range.min, -1.f);
    EXPECT_EQ(range.max, 2.f);
    const ValueRange none = validRange(std::vector<float>{nan, nan});
    EXPECT_TRUE(std::isnan(none.min) && std::isnan(none.max));
    EXPECT_TRUE(std::isnan(validRange({}).min));
}

TEST(VolumeSlices, RejectAVolumeOfAnotherSize)
{
    const fs::path dir = fs::temp_directory_path() / ("kinfu_slices_" + std::to_string(::getpid()));
    EXPECT_THROW(writeVolumeSlices(std::vector<float>(7), 2, 2, 2, dir.string(), "TSDFValues"), std::invalid_argument);
    EXPECT_FALSE(fs::exists(dir));
}

// ------------------------------------------------------------------ TUM dataset

class TumDatasetTest : public ::testing::Test {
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
        try {
            const TumDataset dataset(dir, "assoc.txt");
        } catch (const std::runtime_error& error) {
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

TEST_F(TumDatasetTest, TakesTheDepthScaleOfTheSequence)
{
    writeAssoc("1.0 0 0 0 0 0 0 1 1.1 depth/0.png 1.2 rgb/0.png\n");
    EXPECT_EQ(TumDataset(dir, "assoc.txt", 1000.f).frame(0).view().depthScale, 1000.f);
    EXPECT_THROW(TumDataset(dir, "assoc.txt", 0.f), std::invalid_argument);
    EXPECT_THROW(TumDataset(dir, "assoc.txt", std::numeric_limits<float>::infinity()), std::invalid_argument);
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
    writer.write("1305031102.175304", first, VolumePlacement::Confirmed);
    writer.write("1305031102.211214", second, VolumePlacement::Confirmed);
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

// The lines of the frames in a provisional placement are held until it is confirmed or the sequence
// ends, and dropped if it is discarded; a frame after which no volume is placed has no line
TEST(TumTrajectoryWriter, WritesThePosesOfTheFramesInAPlacedVolume)
{
    using enum VolumePlacement;
    // The frames that have a line in the trajectory of a sequence whose frame i is followed by
    // placements[i]; the pose of frame i is a translation by i along x, its timestamp i
    const auto framesWithALine = [](const std::vector<VolumePlacement>& placements) {
        const fs::path path = fs::temp_directory_path() / ("kinfu_placements_" + std::to_string(::getpid()) + ".txt");
        TumTrajectoryWriter writer(path);
        for (std::size_t frame = 0; frame < placements.size(); ++frame) {
            const Eigen::Isometry3d pose(Eigen::Translation3d(static_cast<double>(frame), 0., 0.));
            writer.write(std::to_string(frame), pose, placements[frame]);
        }
        writer.close();
        std::vector<double> frames;
        for (const trajectory_evaluation::StampedPose& pose : trajectory_evaluation::readTrajectory(path.string())) {
            EXPECT_EQ(pose.pose.translation().x(), pose.timestamp);
            frames.push_back(pose.timestamp);
        }
        fs::remove(path);
        return frames;
    };
    // Frame 1 places the volume, frame 2 discards the placement, frame 3 places it again and frame 4
    // confirms it
    EXPECT_EQ(framesWithALine({None, Provisional, None, Provisional, Confirmed, Confirmed}),
              (std::vector<double>{3., 4., 5.}));
    // A provisional placement until the end
    EXPECT_EQ(framesWithALine({None, Provisional, Provisional}), (std::vector<double>{1., 2.}));
    EXPECT_EQ(framesWithALine({None, None}), std::vector<double>{});
}

TEST(TumTrajectoryWriter, FailsIfTheFileCannotBeCreated)
{
    EXPECT_THROW(TumTrajectoryWriter("/nonexistent/dir/trajectory.txt"), std::runtime_error);
}

// ------------------------------------------------------------------ options

namespace {
std::variant<Options, HelpRequest> parse(std::vector<std::string> args)
{
    args.insert(args.begin(), "kinect_fusion");
    std::vector<const char*> argv;
    for (const std::string& a : args)
        argv.push_back(a.c_str());
    return parseCommandLine(static_cast<int>(argv.size()), argv.data());
}

Options parseOptions(const std::vector<std::string>& args)
{
    return std::get<Options>(parse(args));
}

// The message of the std::invalid_argument that parsing args throws
std::string parseError(const std::vector<std::string>& args)
{
    try {
        (void)parse(args);
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    ADD_FAILURE() << "no error";
    return {};
}
} // namespace

TEST(Options, Defaults)
{
    const Options o = parseOptions({});
    EXPECT_EQ(o.input, "data/rgbd_dataset_freiburg1_xyz");
    EXPECT_EQ(o.associationFile, "rgbd_assoc_poses.txt");
    // The camera of the fr1 sequences
    EXPECT_EQ(o.camera.fx, 517.3f);
    EXPECT_EQ(o.camera.fy, 516.5f);
    EXPECT_EQ(o.camera.cx, 318.6f);
    EXPECT_EQ(o.camera.cy, 255.3f);
    EXPECT_EQ(o.camera.depthScale, 5000.f);
    EXPECT_EQ(o.tracker, Tracker::OpenclIcp);
    EXPECT_EQ(o.settings.volume.resolution, 256);
    EXPECT_EQ(o.settings.volume.size, 3.f);
    EXPECT_EQ(o.settings.volume.maxTruncation, 0.03f);
    EXPECT_EQ(o.settings.volume.minTruncation, 0.03f);
    EXPECT_EQ(o.settings.volume.maxWeight, 128.f);
    EXPECT_EQ(o.settings.depthRange.min, 0.01f);
    EXPECT_EQ(o.settings.depthRange.max, 3.f);
    EXPECT_FALSE(o.headless);
    EXPECT_EQ(o.maxFrames, 0u);
    EXPECT_EQ(o.slicesDir, "slices");
    EXPECT_TRUE(o.trajectory.empty());
    EXPECT_TRUE(o.openclDevice.empty());
}

TEST(Options, ParsesTheCamera)
{
    // fr3
    const Options o = parseOptions({"--fx", "535.4", "--fy", "539.2", "--cx", "320.1", "--cy", "247.6",
                                    "--depth-scale", "1000", "--depth-min", "0.4"});
    EXPECT_EQ(o.camera.fx, 535.4f);
    EXPECT_EQ(o.camera.fy, 539.2f);
    EXPECT_EQ(o.camera.cx, 320.1f);
    EXPECT_EQ(o.camera.cy, 247.6f);
    EXPECT_EQ(o.camera.depthScale, 1000.f);
    EXPECT_EQ(o.settings.depthRange.min, 0.4f);

    // The intrinsics of the reconstruction, for the size of the images of the sequence
    const Intrinsics intrinsics = o.camera.intrinsics(640, 480);
    EXPECT_EQ(intrinsics.fx, 535.4f);
    EXPECT_EQ(intrinsics.fy, 539.2f);
    EXPECT_EQ(intrinsics.cx, 320.1f);
    EXPECT_EQ(intrinsics.cy, 247.6f);
    EXPECT_EQ(intrinsics.width, 640);
    EXPECT_EQ(intrinsics.height, 480);
}

// Every option that tools/benchmark.sh and the end-to-end tests use
TEST(Options, ParsesOptions)
{
    const Options o = parseOptions(
        {"--input", "/data/seq", "--filename", "other.txt", "--volume-res", "64", "--volume-size", "2.5",
         "--depth-truncation", "4", "--tsdf-max-trunc", "0.05", "--tsdf-min-trunc", "0.04", "--tsdf-max-weight", "64",
         "--tracker", "gt", "--headless", "--max-frames", "5", "--slices-dir", "", "--trajectory",
         "/out/trajectory.txt", "--opencl-device", "Ryzen"});
    EXPECT_EQ(o.input, "/data/seq");
    EXPECT_EQ(o.associationFile, "other.txt");
    EXPECT_EQ(o.settings.volume.resolution, 64);
    EXPECT_EQ(o.settings.volume.size, 2.5f);
    EXPECT_EQ(o.settings.depthRange.max, 4.f);
    EXPECT_EQ(o.settings.volume.maxTruncation, 0.05f);
    EXPECT_EQ(o.settings.volume.minTruncation, 0.04f);
    EXPECT_EQ(o.settings.volume.maxWeight, 64.f);
    EXPECT_EQ(o.tracker, Tracker::GroundTruth);
    EXPECT_TRUE(o.headless);
    EXPECT_EQ(o.maxFrames, 5u);
    EXPECT_TRUE(o.slicesDir.empty());
    EXPECT_EQ(o.trajectory, "/out/trajectory.txt");
    EXPECT_EQ(o.openclDevice, "Ryzen");

    EXPECT_EQ(parseOptions({"-i", "/data/seq", "-f", "other.txt"}).associationFile, "other.txt");
}

TEST(Options, TrackerSelectsTheSourceOfThePoses)
{
    EXPECT_EQ(parseOptions({"--tracker", "gt"}).tracker, Tracker::GroundTruth);
    EXPECT_EQ(parseOptions({"--tracker", "cpu"}).tracker, Tracker::CpuIcp);
    EXPECT_EQ(parseOptions({"--tracker", "opencl"}).tracker, Tracker::OpenclIcp);
    const std::string description = describe(parseOptions({"--tracker", "opencl"}));
    EXPECT_NE(description.find("tracker: opencl\n"), std::string::npos) << description;
}

TEST(Options, UseIcpSelectsTheTracker)
{
    EXPECT_EQ(parseOptions({"--use-icp", "0"}).tracker, Tracker::GroundTruth);
    EXPECT_EQ(parseOptions({"--use-icp", "1"}).tracker, Tracker::CpuIcp);
    EXPECT_NE(parseError({"--use-icp", "0", "--tracker", "gt"}).find("excludes"), std::string::npos);
}

TEST(Options, HelpListsTheOptions)
{
    const std::variant<Options, HelpRequest> result = parse({"--volume-res", "0", "--help"});
    ASSERT_TRUE(std::holds_alternative<HelpRequest>(result));
    const std::string& help = std::get<HelpRequest>(result).text;
    for (const char* option :
         {"--input", "--filename", "--fx", "--fy", "--cx", "--cy", "--depth-scale", "--tracker", "--use-icp",
          "--volume-res", "--volume-size", "--depth-min", "--depth-truncation", "--tsdf-max-trunc", "--tsdf-min-trunc",
          "--tsdf-max-weight", "--headless", "--max-frames", "--slices-dir", "--trajectory", "--opencl-device"})
        EXPECT_NE(help.find(option), std::string::npos) << option;
}

TEST(Options, RejectsInvalidValuesNamingTheOption)
{
    EXPECT_EQ(parseError({"--volume-res", "0"}), "--volume-res must be in the range 1..1024");
    EXPECT_EQ(parseError({"--volume-res", "4096"}), "--volume-res must be in the range 1..1024");
    EXPECT_EQ(parseError({"--volume-size", "-1"}), "--volume-size must be positive");
    EXPECT_EQ(parseError({"--fx", "0"}), "--fx must be positive");
    EXPECT_EQ(parseError({"--fy", "-500"}), "--fy must be positive");
    EXPECT_EQ(parseError({"--cx", "nan"}), "--cx must be a finite number");
    EXPECT_EQ(parseError({"--cy", "inf"}), "--cy must be a finite number");
    EXPECT_EQ(parseError({"--depth-scale", "0"}), "--depth-scale must be positive");
    EXPECT_EQ(parseError({"--depth-min", "-1"}), "--depth-min must not be negative");
    EXPECT_EQ(parseError({"--depth-min", "inf"}), "--depth-min must be a finite number");
    EXPECT_EQ(parseError({"--depth-truncation", "nan"}), "--depth-truncation must be a finite number");
    EXPECT_EQ(parseError({"--depth-truncation", "inf"}), "--depth-truncation must be a finite number");
    EXPECT_EQ(parseError({"--depth-min", "3"}), "--depth-truncation must be larger than --depth-min");
    EXPECT_EQ(parseError({"--tsdf-max-trunc", "0"}), "--tsdf-max-trunc must be positive");
    EXPECT_EQ(parseError({"--tsdf-min-trunc", "0"}), "--tsdf-min-trunc must be positive");
    EXPECT_EQ(parseError({"--tsdf-max-weight", "0"}), "--tsdf-max-weight must be positive");
    // Positive, but not a value that the reconstruction can use
    for (const char* option : {"--fx", "--fy", "--depth-scale", "--volume-size", "--tsdf-max-trunc",
                               "--tsdf-min-trunc", "--tsdf-max-weight"})
        EXPECT_EQ(parseError({option, "inf"}), std::string(option) + " must be a finite number");
    for (const std::vector<std::string>& args : std::vector<std::vector<std::string>>{
             {"--unknown-option"}, {"--tracker", "orb"}, {"--max-frames", "-1"}, {"--volume-res", "many"}})
        EXPECT_NE(parseError(args).find("--help lists the options"), std::string::npos) << args.front();
}

TEST(Options, DescribesEveryOption)
{
    const std::string description = describe(parseOptions({"--tracker", "gt", "--trajectory", "t.txt"}));
    EXPECT_NE(description.find("tracker: gt\n"), std::string::npos) << description;
    EXPECT_NE(description.find("trajectory: t.txt\n"), std::string::npos) << description;
    for (const char* option :
         {"input", "filename", "fx", "fy", "cx", "cy", "depth-scale", "volume-res", "volume-size", "depth-min",
          "depth-truncation", "tsdf-max-trunc", "tsdf-min-trunc", "tsdf-max-weight", "headless", "max-frames",
          "slices-dir", "opencl-device"})
        EXPECT_NE(description.find(std::string(option) + ": "), std::string::npos) << option;
}

} // namespace kinfu::app::test
