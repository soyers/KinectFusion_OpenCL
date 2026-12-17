// Writes a small synthetic sequence in the TUM RGB-D format used by the main program:
//   <output>/depth/<i>.png, <output>/rgb/<i>.png, <output>/rgbd_assoc_poses.txt and the ground
//   truth trajectory <output>/groundtruth.txt
// The ground truth poses are expressed in a world frame that is far away from the first
// camera (like in the real TUM sequences), so the program must use poses relative to frame 0.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <opencv2/imgcodecs.hpp>

#include "synthetic_scene.hpp"

int main(int argc, char* argv[])
{
    if (argc < 2)
    {
        std::cerr << "usage: " << argv[0] << " <output dir> [frames]" << std::endl;
        return 2;
    }
    const std::filesystem::path out(argv[1]);
    const int frames = argc > 2 ? std::atoi(argv[2]) : 6;
    std::filesystem::create_directories(out / "depth");
    std::filesystem::create_directories(out / "rgb");

    const synthetic::Scene scene = synthetic::defaultScene();
    const synthetic::Intrinsics intr = synthetic::Intrinsics::tum();

    // Arbitrary transformation from the scene to the "world" frame of the ground truth
    const Eigen::Matrix4f sceneToWorld = synthetic::makePose(30.f, -10.f, Eigen::Vector3f(1.3f, 0.6f, 1.6f));

    std::ofstream assoc(out / "rgbd_assoc_poses.txt");
    assoc << "# timestamp tx ty tz qx qy qz qw depth_timestamp depth_file rgb_timestamp rgb_file\n";
    assoc << std::fixed << std::setprecision(7);
    std::ofstream groundTruth(out / "groundtruth.txt");
    groundTruth << "# timestamp tx ty tz qx qy qz qw\n";

    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(frames);
    for (int i = 0; i < frames; ++i)
    {
        const synthetic::Rendering r = synthetic::render(scene, intr, poses[i], 4.f);

        // TUM depth: 16 bit, 5000 units per meter, 0 = no measurement
        cv::Mat depth16(r.depth.size(), CV_16UC1);
        for (int v = 0; v < r.depth.rows; ++v)
            for (int u = 0; u < r.depth.cols; ++u)
            {
                const float d = r.depth.at<float>(v, u);
                depth16.at<uint16_t>(v, u) = std::isnan(d) ? 0 : cv::saturate_cast<uint16_t>(d * 5000.f + 0.5f);
            }
        cv::Mat color8;
        r.color.convertTo(color8, CV_8UC3, 255.0);

        const std::string depthFile = "depth/" + std::to_string(i) + ".png";
        const std::string colorFile = "rgb/" + std::to_string(i) + ".png";
        if (!cv::imwrite((out / depthFile).string(), depth16) || !cv::imwrite((out / colorFile).string(), color8))
        {
            std::cerr << "failed to write images to " << out << std::endl;
            return 1;
        }

        const Eigen::Matrix4f world = sceneToWorld * poses[i];
        const Eigen::Quaternionf q(Eigen::Matrix3f(world.topLeftCorner<3, 3>()));
        const double t = 1000.0 + i / 30.0;
        std::ostringstream pose;
        pose << std::fixed << std::setprecision(7) << t << " " << world(0, 3) << " " << world(1, 3) << " " << world(2, 3) << " "
             << q.x() << " " << q.y() << " " << q.z() << " " << q.w();
        groundTruth << pose.str() << "\n";
        assoc << pose.str() << " " << t << " " << depthFile << " " << t << " " << colorFile << "\n";
    }
    std::cout << "wrote " << frames << " frames to " << out << std::endl;
    return 0;
}
