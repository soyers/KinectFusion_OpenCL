#include <iostream>
#include <vector>

#include <Eigen/Dense>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/rgbd.hpp>
#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif

#include "math.hpp"
#include "tsdf.hpp"
#include "OpenclFrame.hpp"
#include "clBuffer.hpp"
#include "kernelExecutors.hpp"
#include "helpers.hpp"
#include "raycaster.hpp"
#include "rgbdBenchTUM.hpp"
#include "paramProvider.hpp"
#include "icp.hpp"
#include "timer.hpp"

#include <string>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <exception>
#include <filesystem>
#include <limits>

#define FRAME_TIME                    33  //in milliseconds, set to <= 0 to disable
#define KINECT                    0   //1 use kinect, 0 use files
#if KINECT
# define CX  319.5f
# define CY  239.5f
# define FX  525.0f
# define FY  525.0f
#else
# define CX  318.6f
# define CY  255.3f
# define FX  517.3f
# define FY  516.5f
#endif


void outputVolume(const float* volume, size_t w, size_t h, size_t d, const std::string& directory, const char* name)
{
  std::filesystem::create_directories(directory);
  cv::Mat mSlice(h, w, CV_32FC1);
  for (size_t z = 0; z < d; ++z) {
    const float* start = volume + (w * h * z);
    float maxValue;
    float minValue;
    calcMinMax(start, w, h, 1, minValue, maxValue);
    //output
    interleave(mSlice, start);
    //Unobserved voxels are NaN, show them like the minimum value
    cv::patchNaNs(mSlice, isnan(minValue) ? 0.0 : minValue);
    if (isnan(minValue) || minValue == maxValue)
        mSlice = 0;
    else
        mSlice = (mSlice - minValue) / (maxValue - minValue);
    std::stringstream ss;
    ss << directory << "/" << name << "_" << z << ".png";
    if (!cv::imwrite(ss.str(), mSlice * 255.f))
        throw std::runtime_error("Unable to write " + ss.str());
  }
  std::cout << "printed slices for " << name << " to " << directory << std::endl;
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


int main(int argc, char * argv[])
{
    //Read parameters
    try
    {
        //Parse command line parameters
        paramProvider paramProv(argc, argv);
        const bool showWindows = !paramProv.isHeadless();

        //Initialize intrinsic camera matirx
        Eigen::Matrix3f k;
        Eigen::Matrix3f kInv;
        k <<    FX, 0.0, CX,
                0.0, FY, CY,
                0.0, 0.0, 1.0;
        kInv = Eigen::Matrix3f(k.inverse());

        //Set up provider object for benchmark data
        rgbdBenchTUM benchProvider(paramProv.inputPath(), paramProv.assocFilename());
        if (benchProvider.size() == 0)
            throw std::runtime_error("The association file does not contain any frames");

        //Init OpenCL context
        OpenclFrame clFrame;

        //Initialize timers
        timer frameTime(clFrame);
        timer tsdfIntegrationTime(clFrame);
        timer raycastTime(clFrame);
        timer icpTime(clFrame);

        //load first frame to determine width and height of our images and initial pose
        benchProvider.fetchData(0);
        cl_uint w = benchProvider.currentDepth().cols;
        cl_uint h = benchProvider.currentDepth().rows;
        Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f initialPose = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f initialPoseInv = Eigen::Matrix4f::Identity();

         //Init ICP
        icp icpInstance(paramProv.depthTruncation(), k);

        if (!paramProv.isUseICP())
        {
            //Use groundtruth poses relative to the first frame, so that the first camera is
            //placed at the origin like in the ICP case and the volume is centered on its view
            initialPose = benchProvider.currentPos();
            initialPoseInv = initialPose.inverse();
        }

        //Init raycaster
        raycaster rc(clFrame, w, h, k);

        //Create buffers
        clBuffer<cl_float> depth(clFrame, w*h);
        clBuffer<cl_float> colorImage(clFrame, w*h*3);
        clBuffer<cl_float> vertexMap(clFrame, w*h*3);
        clBuffer<cl_float> normalMap(clFrame, w*h*3);
        tsdf tsdfInstance(clFrame, paramProv.volumeRes(), paramProv.volumeSize());

        //Fuse every frame into TSDF
        Eigen::Matrix4f centroidTrans = Eigen::Matrix4f(Eigen::Matrix4f::Identity());

        //Define variables for icp
        cv::Mat raycastDepth(h, w, CV_32FC1);
        cv::Mat raycastColor(h, w, CV_32FC3);
        cv::Mat nextDepth(h, w, CV_32FC1);
        cv::Mat nextColor(h, w, CV_32FC3);

        //Define maximum number of frames
        cl_uint maxNumFrames = benchProvider.size();
        if (paramProv.maxFrames() > 0 && paramProv.maxFrames() < maxNumFrames)
            maxNumFrames = paramProv.maxFrames();
        cl_uint trackingFailures = 0;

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

        for (cl_uint frameNumber = 0; frameNumber < maxNumFrames; ++frameNumber)
        {
            //Start timer for entire frame
            frameTime.start();

            //Fetch current frame
            benchProvider.fetchData(frameNumber);
            if ((cl_uint)benchProvider.currentDepth().cols != w || (cl_uint)benchProvider.currentDepth().rows != h)
                throw std::runtime_error("All frames of a sequence must have the same size");

            //Copy depth and color to buffer
            layer(depth.hostBuffer(), benchProvider.currentDepth());
            depth.upload();
            layer(colorImage.hostBuffer(), benchProvider.currentColor());
            colorImage.upload();

            //Run vertexmap Kernel (Sets invalid depth to nan which is needed by ICP algorithm in OpenCV)
            calculateVertexMap(clFrame, vertexMap.deviceBuffer(), depth.deviceBuffer(), convertEigen(kInv), paramProv.depthTruncation(), (cl_uint)w, (cl_uint)h);

            //Calculate centroid of first frame fo center volume around desired object
            if (frameNumber == 0) {
                vertexMap.download();
                Eigen::Vector3f cent = convertEigen(calculateCentroid(vertexMap.hostBuffer(), w, h));
                centroidTrans.topRightCorner<3, 1>() = -cent;
            }

            //Find new pose
            bool tracked = true;
            if (paramProv.isUseICP())
            {
                //Start ICP timer
                icpTime.start();
                //Depth with nan for invalid values
                depth.download();
                interleave(nextDepth, depth.hostBuffer());

                cv::cvtColor(benchProvider.currentColor(), nextColor, cv::COLOR_BGR2GRAY);
                //Approximate new pose using ICP
                if (frameNumber > 0)
                {
                    tracked = icpInstance.calculateTransform(raycastColor, raycastDepth, nextColor, nextDepth);
                }

                pose = icpInstance.getCurrPos();
                //Stop ICP timer
                icpTime.end();
            }
            else
            {
                pose = initialPoseInv * benchProvider.currentPos();
            }

            //calculate current pose, the previous one if tracking failed
            Eigen::Matrix4f trans = centroidTrans * pose;
            if (trajectory.is_open())
                writeTumPose(trajectory, benchProvider.currentDepthTimestamp(), trans);

            //Run normalmap Kernel
            calculateNormalMap(clFrame, normalMap.deviceBuffer(), vertexMap.deviceBuffer(), paramProv.normalDerivTrunc(), w, h);

            if (tracked)
            {
                //Start tsdf integration timer
                tsdfIntegrationTime.start();
                //Integrate frame into tsdf volume
                tsdfInstance.integrate(depth.deviceBuffer(), colorImage.deviceBuffer(), k, Eigen::Matrix4f(trans.inverse()), paramProv.tsdfMaxTrunc(), paramProv.tsdfMinTrunc(), paramProv.tsdfMaxWeight(), w, h, paramProv.volumeRes(), paramProv.volumeSize());
                //Stop tsdf integration timer
                tsdfIntegrationTime.end();

                //Start raycast timer
                raycastTime.start();
                //Raycast volume
                rc.raycastVolume(tsdfInstance, trans);
                //Stop raycast timer
                raycastTime.end();

                //Set raycast depth and color for the next frame (model prediction for ICP)
                rc.depthMapBuffer().download();
                rc.colorMapBuffer().download();
                interleave(raycastDepth, rc.depthMapBuffer().hostBuffer());
                interleave(raycastColor, rc.colorMapBuffer().hostBuffer());

                //Report how well the model predicted from the current pose explains the measured depth
                {
                    const cv::Mat measured = benchProvider.currentDepth();
                    size_t validMeasurements = 0, covered = 0;
                    double depthDiffSum = 0.0;
                    for (int v = 0; v < measured.rows; ++v)
                    {
                        for (int u = 0; u < measured.cols; ++u)
                        {
                            const float d = measured.at<float>(v, u);
                            if (!isValidDepth(d, paramProv.depthTruncation())) continue;
                            ++validMeasurements;
                            const float r = raycastDepth.at<float>(v, u);
                            if (isnan(r)) continue;
                            ++covered;
                            depthDiffSum += std::fabs(r - d);
                        }
                    }
                    //8 significant digits, so that comparisons of runs are not limited by the printed precision
                    std::ostringstream agreementLine;
                    agreementLine << std::setprecision(8)
                                  << "Model agreement: coverage=" << (validMeasurements ? (double)covered / validMeasurements : 0.0)
                                  << " mean_abs_depth_diff=" << (covered ? depthDiffSum / covered : 0.0);
                    std::cout << agreementLine.str() << std::endl;
                }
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
                normalMap.download();
                show3DData(normalMap.hostBuffer(), w, h, "Normals", 100, 50);

                rc.normalMapBuffer().download();
                show3DData(rc.normalMapBuffer().hostBuffer(), w, h, "RaycastNormals", 100, 50+h);

                show3DData(rc.colorMapBuffer().hostBuffer(), w, h, "Raycast Colors", 100+w, 50);

                rc.vertexMapBuffer().download();
                show3DData(rc.vertexMapBuffer().hostBuffer(), w, h, "Raycast Vertices", 100+w*2, 50);

                displayImage(raycastDepth, "Raycast Depth", 100+w, 50+h);

                displayImage(benchProvider.currentDepth(), "Depth", 100+w*2, 50+h);
                cv::waitKey(FRAME_TIME);
            }

            std::cout << "Frame: " << frameNumber << (tracked ? " integrated" : " not integrated (tracking failed)") << std::endl;

            //Stop timer for entire frame
            frameTime.end();

            //Print timings
            std::cout << "Frame time: " <<  frameTime.measurement() * 1000.f << "ms" << std::endl;
            if (paramProv.isUseICP())
                std::cout << "ICP time: " <<  icpTime.measurement() * 1000.f << "ms" << std::endl;
            if (tracked)
            {
                std::cout << "TSDF integration time: " <<  tsdfIntegrationTime.measurement() * 1000.f << "ms" << std::endl;
                std::cout << "Raycast time: " <<  raycastTime.measurement() * 1000.f << "ms" << std::endl;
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
            tsdfInstance.valuesBuffer().download();
            outputVolume(tsdfInstance.valuesBuffer().hostBuffer(), paramProv.volumeRes(), paramProv.volumeRes(), paramProv.volumeRes(), paramProv.slicesDir(), "TSDFValues");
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
