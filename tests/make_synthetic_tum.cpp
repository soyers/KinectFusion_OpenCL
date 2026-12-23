// Writes a small synthetic sequence in the TUM RGB-D format used by the main program:
//   <output>/depth/<i>.png, <output>/rgb/<i>.png, <output>/rgbd_assoc_poses.txt and the ground
//   truth trajectory <output>/groundtruth.txt
// The ground truth poses are expressed in a world frame that is far away from the first
// camera (like in the real TUM sequences), so the program must use poses relative to frame 0.
//
//   make_synthetic_tum <output dir> [<frames> [--untrackable-frame <i>] [--resized-frame <i>]
//                                             [--depth-scale <units per metre>] [--empty-frame <i>]
//                                             [--sparse-frame <i>] [--turned-frame <i>]
//                                             [--scene default|clutter]]
//
// --untrackable-frame replaces frame i by a view from 0.6 m further back, a jump that the tracker
// can not follow: the ICP of the pipeline pairs only points at most 0.10 m apart
// (IcpSettings::maxDistance), so it finds no correspondences, and it accepts at most 0.15 m of motion
// between two frames (IcpSolverSettings::maxTranslation). The search for the camera does not find it
// either: it starts from the places where the camera has been and pairs points at most 0.25 m apart.
// --resized-frame renders frame i with half the image size (and half the focal lengths).
// --depth-scale writes the depth in other units than the 5000 per metre of the TUM sequences.
// --empty-frame writes frame i without a valid depth.
// --sparse-frame keeps only the depths of frame i in a centred square of 111 x 111 pixels, 4% of
// the image: enough to place the volume (see Pipeline::processFrame), too few for tracking the next
// complete frame against the model predicted from them.
// --turned-frame turns the camera of frame i to the right by 20 degrees, more than the tracker accepts
// between two frames (IcpSolverSettings::maxRotationDeg): the pipeline has to find the camera in the
// volume, at this frame and at the next one, which looks ahead again.
// --scene clutter shows a scene with more relief than the default one: the pipeline only accepts a camera
// that it found if the frame determines the pose well.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "synthetic_scene.hpp"

int main(int argc, char* argv[])
{
    const int frames = argc > 2 ? std::atoi(argv[2]) : 6;
    int untrackableFrame = -1;
    int resizedFrame = -1;
    float depthScale = 5000.f;
    int emptyFrame = -1;
    int sparseFrame = -1;
    int turnedFrame = -1;
    synthetic::Scene scene = synthetic::defaultScene();
    bool valid = argc == 2 || (argc >= 3 && argc % 2 == 1);
    for (int i = 3; valid && i + 1 < argc; i += 2) {
        const std::string option = argv[i];
        if (option == "--untrackable-frame")
            untrackableFrame = std::atoi(argv[i + 1]);
        else if (option == "--resized-frame")
            resizedFrame = std::atoi(argv[i + 1]);
        else if (option == "--depth-scale")
            depthScale = std::strtof(argv[i + 1], nullptr);
        else if (option == "--empty-frame")
            emptyFrame = std::atoi(argv[i + 1]);
        else if (option == "--sparse-frame")
            sparseFrame = std::atoi(argv[i + 1]);
        else if (option == "--turned-frame")
            turnedFrame = std::atoi(argv[i + 1]);
        else if (option == "--scene" && argv[i + 1] == std::string("clutter"))
            scene = synthetic::clutterScene();
        else if (option == "--scene" && argv[i + 1] == std::string("default"))
            scene = synthetic::defaultScene();
        else
            valid = false;
    }
    // Frame 0 is never tracked, it defines the origin and the image size, but its depth can be missing
    const auto validFrame = [frames](int frame, int first) {
        return frame == -1 || (frame >= first && frame < frames);
    };
    if (!valid || !validFrame(untrackableFrame, 1) || !validFrame(resizedFrame, 1) || !validFrame(emptyFrame, 0) ||
        !validFrame(sparseFrame, 0) || !validFrame(turnedFrame, 1) || !(depthScale > 0.f)) {
        std::cerr << "usage: " << argv[0]
                  << " <output dir> [<frames> [--untrackable-frame <i>] [--resized-frame <i>]"
                     " [--depth-scale <units per metre>] [--empty-frame <i>] [--sparse-frame <i>]"
                     " [--turned-frame <i>] [--scene default|clutter]]"
                  << std::endl;
        return 2;
    }
    const std::filesystem::path out(argv[1]);
    std::filesystem::create_directories(out / "depth");
    std::filesystem::create_directories(out / "rgb");

    const synthetic::Intrinsics intr = synthetic::Intrinsics::tum();

    // Arbitrary transformation from the scene to the "world" frame of the ground truth
    const Eigen::Matrix4f sceneToWorld = synthetic::makePose(30.f, -10.f, Eigen::Vector3f(1.3f, 0.6f, 1.6f));

    std::ofstream assoc(out / "rgbd_assoc_poses.txt");
    assoc << "# timestamp tx ty tz qx qy qz qw depth_timestamp depth_file rgb_timestamp rgb_file\n";
    assoc << std::fixed << std::setprecision(7);
    std::ofstream groundTruth(out / "groundtruth.txt");
    groundTruth << "# timestamp tx ty tz qx qy qz qw\n";

    std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(frames);
    if (untrackableFrame >= 0)
        poses[untrackableFrame] =
            poses[untrackableFrame] * synthetic::makePose(0.f, 0.f, Eigen::Vector3f(0.f, 0.f, -0.6f));
    if (turnedFrame >= 0)
        poses[turnedFrame] = poses[turnedFrame] * synthetic::makePose(20.f, 0.f, Eigen::Vector3f::Zero());
    for (int i = 0; i < frames; ++i) {
        const synthetic::Intrinsics frameIntrinsics = i == resizedFrame ? intr.scaled(2) : intr;
        const synthetic::Rendering r = synthetic::render(scene, frameIntrinsics, poses[i], 4.f);

        // TUM depth: 16 bit, depthScale (in TUM 5000) units per meter, 0 = no measurement
        const int sparseSide = 111;
        const cv::Rect sparseWindow((r.depth.cols - sparseSide) / 2, (r.depth.rows - sparseSide) / 2, sparseSide,
                                    sparseSide);
        cv::Mat depth16(r.depth.size(), CV_16UC1);
        for (int v = 0; v < r.depth.rows; ++v)
            for (int u = 0; u < r.depth.cols; ++u) {
                const float d = r.depth.at<float>(v, u);
                const bool measured =
                    !std::isnan(d) && i != emptyFrame && (i != sparseFrame || sparseWindow.contains(cv::Point(u, v)));
                depth16.at<uint16_t>(v, u) = measured ? cv::saturate_cast<uint16_t>(d * depthScale + 0.5f) : 0;
            }
        cv::Mat color8;
        r.color.convertTo(color8, CV_8UC3, 255.0);

        const std::string depthFile = "depth/" + std::to_string(i) + ".png";
        const std::string colorFile = "rgb/" + std::to_string(i) + ".png";
        if (!cv::imwrite((out / depthFile).string(), depth16) || !cv::imwrite((out / colorFile).string(), color8)) {
            std::cerr << "failed to write images to " << out << std::endl;
            return 1;
        }

        const Eigen::Matrix4f world = sceneToWorld * poses[i];
        const Eigen::Quaternionf q(Eigen::Matrix3f(world.topLeftCorner<3, 3>()));
        const double t = 1000.0 + i / 30.0;
        std::ostringstream pose;
        pose << std::fixed << std::setprecision(7) << t << " " << world(0, 3) << " " << world(1, 3) << " "
             << world(2, 3) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w();
        groundTruth << pose.str() << "\n";
        assoc << pose.str() << " " << t << " " << depthFile << " " << t << " " << colorFile << "\n";
    }
    std::cout << "wrote " << frames << " frames to " << out << std::endl;
    return 0;
}
