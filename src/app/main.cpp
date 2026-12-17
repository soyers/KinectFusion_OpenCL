#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/device.hpp"
#include "kinfu/gpu/stopwatch.hpp"
#include "kinfu/intrinsics.hpp"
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

Eigen::Matrix3f cameraMatrix(const Intrinsics& intrinsics)
{
    Eigen::Matrix3f k;
    k << intrinsics.fx, 0.f, intrinsics.cx,
         0.f, intrinsics.fy, intrinsics.cy,
         0.f, 0.f, 1.f;
    return k;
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
void writeTumPose(std::ostream& out, const std::string& timestamp, const Eigen::Matrix4f& pose)
{
    const Eigen::Quaternionf q = Eigen::Quaternionf(Eigen::Matrix3f(pose.topLeftCorner<3, 3>())).normalized();
    out << timestamp << std::setprecision(std::numeric_limits<float>::max_digits10)
        << " " << pose(0, 3) << " " << pose(1, 3) << " " << pose(2, 3)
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
        TumDataset benchProvider(paramProv.inputPath(), paramProv.assocFilename());
        if (benchProvider.size() == 0)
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
        benchProvider.fetchData(0);
        const Intrinsics intrinsics = fr1Camera(benchProvider.currentDepth().cols, benchProvider.currentDepth().rows);
        const int w = intrinsics.width;
        const int h = intrinsics.height;
        const std::size_t pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f initialPose = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f initialPoseInv = Eigen::Matrix4f::Identity();

         //Init ICP
        CpuIcp icpInstance(paramProv.depthTruncation(), cameraMatrix(intrinsics));

        if (!paramProv.isUseICP())
        {
            //Use groundtruth poses relative to the first frame, so that the first camera is
            //placed at the origin like in the ICP case and the volume is centered on its view
            initialPose = benchProvider.currentPos();
            initialPoseInv = initialPose.inverse();
        }

        //Components of the reconstruction and the buffers of the input frame
        SurfaceMeasurement surfaceMeasurement(context, queue,
                                              SurfaceMeasurement::buildProgram(context, device.device()), intrinsics,
                                              {paramProv.depthTruncation(), paramProv.normalDerivTrunc()});
        const TsdfSettings tsdfSettings{static_cast<int>(paramProv.volumeRes()), paramProv.volumeSize(),
                                        paramProv.tsdfMaxTrunc(), paramProv.tsdfMinTrunc(), paramProv.tsdfMaxWeight()};
        TsdfVolume tsdfInstance(context, queue, TsdfVolume::buildProgram(context, device.device()), tsdfSettings);
        Raycaster rc(context, queue, Raycaster::buildProgram(context, device.device()), intrinsics);
        const cl::Buffer depth = gpu::createBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * pixels, "the depth image");
        const cl::Buffer colorImage =
            gpu::createBuffer(context, CL_MEM_READ_ONLY, 3 * sizeof(float) * pixels, "the color image");
        std::vector<float> hostDepth(pixels);
        std::vector<float> hostColors(3 * pixels);
        std::vector<float> hostMap(3 * pixels);

        //Fuse every frame into TSDF
        Eigen::Matrix4f centroidTrans = Eigen::Matrix4f(Eigen::Matrix4f::Identity());

        //Define variables for icp
        cv::Mat raycastDepth(h, w, CV_32FC1);
        cv::Mat raycastColor(h, w, CV_32FC3);
        cv::Mat nextDepth(h, w, CV_32FC1);
        cv::Mat nextColor(h, w, CV_32FC3);

        //Define maximum number of frames
        std::size_t maxNumFrames = benchProvider.size();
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
            benchProvider.fetchData(frameNumber);
            if (benchProvider.currentDepth().cols != w || benchProvider.currentDepth().rows != h)
                throw std::runtime_error("All frames of a sequence must have the same size");

            //Copy depth and color to buffer
            layer(hostDepth.data(), benchProvider.currentDepth());
            gpu::upload(queue, depth, std::span<const float>(hostDepth));
            layer(hostColors.data(), benchProvider.currentColor());
            gpu::upload(queue, colorImage, std::span<const float>(hostColors));

            //Vertex and normal map, sets invalid depth to nan which is needed by ICP algorithm in OpenCV
            surfaceMeasurement.compute(depth);

            //Calculate centroid of first frame fo center volume around desired object
            if (frameNumber == 0) {
                gpu::download(queue, surfaceMeasurement.vertices(), std::span<float>(hostMap));
                const Eigen::Vector3f cent = calculateCentroid(hostMap.data(), w, h);
                centroidTrans.topRightCorner<3, 1>() = -cent;
            }

            //Find new pose
            bool tracked = true;
            double icpMilliseconds = 0.;
            if (paramProv.isUseICP())
            {
                icpTime.start();
                //Depth with nan for invalid values
                gpu::download(queue, depth, std::span<float>(hostDepth));
                interleave(nextDepth, hostDepth.data());

                cv::cvtColor(benchProvider.currentColor(), nextColor, cv::COLOR_BGR2GRAY);
                //Approximate new pose using ICP
                if (frameNumber > 0)
                {
                    tracked = icpInstance.calculateTransform(raycastColor, raycastDepth, nextColor, nextDepth);
                }

                pose = icpInstance.getCurrPos();
                icpMilliseconds = icpTime.elapsedMilliseconds();
            }
            else
            {
                pose = initialPoseInv * benchProvider.currentPos();
            }

            //calculate current pose, the previous one if tracking failed
            Eigen::Matrix4f trans = centroidTrans * pose;
            if (trajectory.is_open())
                writeTumPose(trajectory, benchProvider.currentDepthTimestamp(), trans);

            double tsdfIntegrationMilliseconds = 0.;
            double raycastMilliseconds = 0.;
            if (tracked)
            {
                tsdfIntegrationTime.start();
                tsdfInstance.integrate(depth, colorImage, intrinsics, trans);
                tsdfIntegrationMilliseconds = tsdfIntegrationTime.elapsedMilliseconds();

                raycastTime.start();
                rc.raycast(tsdfInstance, trans);
                raycastMilliseconds = raycastTime.elapsedMilliseconds();

                //Set raycast depth and color for the next frame (model prediction for ICP)
                gpu::download(queue, rc.depth(), std::span<float>(hostDepth));
                interleave(raycastDepth, hostDepth.data());
                gpu::download(queue, rc.colors(), std::span<float>(hostColors));
                interleave(raycastColor, hostColors.data());

                //Report how well the model predicted from the current pose explains the measured depth
                const ModelAgreement agreement = modelAgreement(benchProvider.currentDepth(), raycastDepth, paramProv.depthTruncation());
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

                displayImage(benchProvider.currentDepth(), "Depth", 100+w*2, 50+h);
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
