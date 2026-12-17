#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/device.hpp"
#include "kinfu/gpu/stopwatch.hpp"
#include "kinfu/input_frame.hpp"
#include "kinfu/intrinsics.hpp"
#include "kinfu/pose.hpp"
#include "kinfu/raycaster.hpp"
#include "kinfu/surface_measurement.hpp"
#include "kinfu/tsdf_volume.hpp"

#include "cpu_icp.hpp"
#include "model_agreement.hpp"
#include "param_provider.hpp"
#include "planar_image.hpp"
#include "tum_dataset.hpp"
#include "viewer.hpp"
#include "volume_slices.hpp"

#define FRAME_TIME                    33  //in milliseconds, set to <= 0 to disable

namespace kinfu::app {
namespace {

// The camera of the fr1 sequences of the TUM RGB-D benchmark, the only ones supported (see
// data/downloadFreiburg.py), for images of width x height pixels
Intrinsics fr1Camera(int width, int height)
{
    return {517.3f, 516.5f, 318.6f, 255.3f, width, height};
}

// The device named by --opencl-device, otherwise by KINFU_OPENCL_DEVICE (see gpu::selectDevice)
gpu::Device openclDevice(paramProvider& parameters)
{
    const std::string name = parameters.openclDevice();
    return gpu::Device({.name = name.empty() ? gpu::deviceNameFromEnvironment() : name});
}

// Identifies the device in the output, results and timings depend on it
void printDevice(const gpu::Device& device)
{
    std::cout << "OpenCL platform: " << device.platform().getInfo<CL_PLATFORM_NAME>() << std::endl;
    std::cout << "OpenCL platform version: " << device.platform().getInfo<CL_PLATFORM_VERSION>() << std::endl;
    std::cout << "OpenCL device: " << device.device().getInfo<CL_DEVICE_NAME>() << std::endl;
    std::cout << "OpenCL device version: " << device.device().getInfo<CL_DEVICE_VERSION>() << std::endl;
    std::cout << "OpenCL driver version: " << device.device().getInfo<CL_DRIVER_VERSION>() << std::endl;
}

// Writes a pose as one line of a TUM RGB-D trajectory: timestamp tx ty tz qx qy qz qw.
// The pose is written with enough digits to be read back exactly.
void writeTumPose(std::ostream& out, const std::string& timestamp, const Eigen::Isometry3d& pose)
{
    const Eigen::Quaterniond q = Eigen::Quaterniond(pose.linear()).normalized();
    const Eigen::Vector3d t = pose.translation();
    out << timestamp << std::setprecision(std::numeric_limits<double>::max_digits10)
        << " " << t.x() << " " << t.y() << " " << t.z()
        << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
}

int run(int argc, char * argv[])
{
    //Read parameters
    try
    {
        //Parse command line parameters
        paramProvider paramProv(argc, argv);
        const bool showWindows = !paramProv.isHeadless();

        //Set up provider object for benchmark data
        TumDataset dataset(paramProv.inputPath(), paramProv.assocFilename());
        if (dataset.size() == 0)
            throw std::runtime_error("The association file does not contain any frames");

        gpu::Device device = openclDevice(paramProv);
        printDevice(device);
        const cl::Context& context = device.context();
        const cl::CommandQueue& queue = device.queue();

        //Initialize timers
        gpu::Stopwatch frameTime(queue);
        gpu::Stopwatch tsdfIntegrationTime(queue);
        gpu::Stopwatch raycastTime(queue);
        gpu::Stopwatch icpTime(queue);

        //load first frame to determine width and height of our images and initial pose
        const TumFrame firstFrame = dataset.frame(0);
        const Intrinsics intrinsics = fr1Camera(firstFrame.depth.cols, firstFrame.depth.rows);
        const int w = intrinsics.width;
        const int h = intrinsics.height;
        const std::size_t pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        //The pose of the camera relative to the camera of the first frame, from the ICP or the
        //ground truth, and the pose of the first camera in the volume, which is centered on the
        //surface seen in the first frame
        const Eigen::Isometry3d T_world_camera0 = firstFrame.T_world_camera;
        Eigen::Isometry3d T_camera0_camera = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d T_volume_camera0 = Eigen::Isometry3d::Identity();
        const CpuIcp icp(intrinsics, paramProv.depthTruncation());

        //Components of the reconstruction
        InputFrame input(context, queue, InputFrame::buildProgram(context, device.device()), intrinsics,
                         paramProv.depthTruncation());
        SurfaceMeasurement surfaceMeasurement(context, queue,
                                              SurfaceMeasurement::buildProgram(context, device.device()), intrinsics,
                                              paramProv.normalDerivTrunc());
        const TsdfSettings tsdfSettings{static_cast<int>(paramProv.volumeRes()), paramProv.volumeSize(),
                                        paramProv.tsdfMaxTrunc(), paramProv.tsdfMinTrunc(), paramProv.tsdfMaxWeight()};
        TsdfVolume tsdfInstance(context, queue, TsdfVolume::buildProgram(context, device.device()), tsdfSettings);
        Raycaster rc(context, queue, Raycaster::buildProgram(context, device.device()), intrinsics);
        std::vector<float> hostMap(3 * pixels);

        //Depth of the frame in metres with NaN where it is invalid, the model prediction of the
        //previous frame for the ICP, and the next image for the ICP
        cv::Mat measuredDepth(h, w, CV_32FC1);
        cv::Mat raycastDepth(h, w, CV_32FC1);
        cv::Mat raycastColor(h, w, CV_32FC3);
        cv::Mat nextGray;
        const auto downloadDepth = [&queue, pixels](const cl::Buffer& buffer, cv::Mat& image) {
            gpu::download(queue, buffer, std::span<float>(image.ptr<float>(), pixels));
        };

        //Define maximum number of frames
        std::size_t maxNumFrames = dataset.size();
        if (paramProv.maxFrames() > 0 && paramProv.maxFrames() < maxNumFrames)
            maxNumFrames = paramProv.maxFrames();
        std::size_t trackingFailures = 0;

        //Estimated camera pose of every frame, identified by the timestamp of its depth image
        std::ofstream trajectory;
        if (!paramProv.trajectoryPath().empty())
        {
            trajectory.open(paramProv.trajectoryPath());
            if (!trajectory.is_open())
                throw std::runtime_error("Unable to write " + paramProv.trajectoryPath());
            trajectory << "# estimated camera poses T_volume_camera" << std::endl
                       << "# timestamp tx ty tz qx qy qz qw" << std::endl;
        }

        for (std::size_t frameNumber = 0; frameNumber < maxNumFrames; ++frameNumber)
        {
            //Start timer for entire frame
            frameTime.start();

            //Fetch current frame
            const TumFrame frame = dataset.frame(frameNumber);
            input.upload(frame.view());
            surfaceMeasurement.compute(input.depth());

            //Calculate centroid of first frame fo center volume around desired object
            if (frameNumber == 0) {
                gpu::download(queue, surfaceMeasurement.vertices(), std::span<float>(hostMap));
                T_volume_camera0.translation() = -calculateCentroid(hostMap.data(), w, h);
            }

            //Find new pose
            bool tracked = true;
            double icpMilliseconds = 0.;
            if (paramProv.isUseICP())
            {
                icpTime.start();
                //Depth with nan for invalid values, as the ICP of OpenCV expects it
                downloadDepth(input.depth(), measuredDepth);

                cv::cvtColor(frame.bgr, nextGray, cv::COLOR_BGR2GRAY);
                //Approximate new pose using ICP
                if (frameNumber > 0)
                {
                    const std::optional<Eigen::Isometry3d> motion =
                        icp.estimateMotion(raycastColor, raycastDepth, nextGray, measuredDepth);
                    tracked = motion.has_value();
                    if (tracked)
                        T_camera0_camera = compose(T_camera0_camera, *motion);
                    else
                        std::cerr << "ICP did not converge, keeping the previous pose" << std::endl;
                }
                icpMilliseconds = icpTime.elapsedMilliseconds();
            }
            else
            {
                downloadDepth(input.depth(), measuredDepth);
                T_camera0_camera = compose(T_world_camera0.inverse(), frame.T_world_camera);
            }

            //calculate current pose, the previous one if tracking failed
            const Eigen::Isometry3d T_volume_camera = compose(T_volume_camera0, T_camera0_camera);
            if (trajectory.is_open())
                writeTumPose(trajectory, frame.depthTimestamp, T_volume_camera);

            double tsdfIntegrationMilliseconds = 0.;
            double raycastMilliseconds = 0.;
            if (tracked)
            {
                tsdfIntegrationTime.start();
                tsdfInstance.integrate(input.depth(), input.colors(), intrinsics, T_volume_camera);
                tsdfIntegrationMilliseconds = tsdfIntegrationTime.elapsedMilliseconds();

                raycastTime.start();
                rc.raycast(tsdfInstance, T_volume_camera);
                raycastMilliseconds = raycastTime.elapsedMilliseconds();

                //Set raycast depth and color for the next frame (model prediction for ICP)
                downloadDepth(rc.depth(), raycastDepth);
                gpu::download(queue, rc.colors(), std::span<float>(hostMap));
                interleave(raycastColor, hostMap.data());

                //Report how well the model predicted from the current pose explains the measured depth
                const ModelAgreement agreement = modelAgreement(measuredDepth, raycastDepth, paramProv.depthTruncation());
                //8 significant digits, so that comparisons of runs are not limited by the printed precision
                std::ostringstream agreementLine;
                agreementLine << std::setprecision(8)
                              << "Model agreement: coverage=" << agreement.coverage
                              << " mean_abs_depth_diff=" << agreement.meanAbsDepthDiff;
                std::cout << agreementLine.str() << std::endl;
            }
            else
            {
                //Fusing the frame at a wrong pose would corrupt the model. The model prediction of
                //the previous frame stays valid for tracking the next frame.
                ++trackingFailures;
                std::cout << "Model agreement: skipped (tracking failed)" << std::endl;
            }

            //Output
            if (showWindows)
            {
                gpu::download(queue, surfaceMeasurement.normals(), std::span<float>(hostMap));
                show3DData(hostMap.data(), w, h, "Normals", 100, 50);

                gpu::download(queue, rc.normals(), std::span<float>(hostMap));
                show3DData(hostMap.data(), w, h, "RaycastNormals", 100, 50+h);

                gpu::download(queue, rc.colors(), std::span<float>(hostMap));
                show3DData(hostMap.data(), w, h, "Raycast Colors", 100+w, 50);

                gpu::download(queue, rc.vertices(), std::span<float>(hostMap));
                show3DData(hostMap.data(), w, h, "Raycast Vertices", 100+w*2, 50);

                displayImage(raycastDepth, "Raycast Depth", 100+w, 50+h);

                displayImage(measuredDepth, "Depth", 100+w*2, 50+h);
                updateWindows(FRAME_TIME);
            }

            std::cout << "Frame: " << frameNumber << (tracked ? " integrated" : " not integrated (tracking failed)") << std::endl;

            //Print timings
            std::cout << "Frame time: " << frameTime.elapsedMilliseconds() << "ms" << std::endl;
            if (paramProv.isUseICP())
                std::cout << "ICP time: " << icpMilliseconds << "ms" << std::endl;
            if (tracked)
            {
                std::cout << "TSDF integration time: " << tsdfIntegrationMilliseconds << "ms" << std::endl;
                std::cout << "Raycast time: " << raycastMilliseconds << "ms" << std::endl;
            }
        }
        std::cout << "Tracking failures: " << trackingFailures << " of " << maxNumFrames << " frames" << std::endl;

        if (trajectory.is_open())
        {
            trajectory.close();
            if (trajectory.fail())
                throw std::runtime_error("Unable to write " + paramProv.trajectoryPath());
        }

        //Print volume slices
        if (!paramProv.slicesDir().empty())
        {
            const std::vector<float> values = gpu::download<float>(queue, tsdfInstance.values());
            const std::size_t res = paramProv.volumeRes();
            writeVolumeSlices(values.data(), res, res, res, paramProv.slicesDir(), "TSDFValues");
        }
    }
    catch (const helpCalled& e)
    {
        std::cout << e.what() << std::endl;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}

} // namespace
} // namespace kinfu::app

int main(int argc, char* argv[])
{
    return kinfu::app::run(argc, argv);
}
