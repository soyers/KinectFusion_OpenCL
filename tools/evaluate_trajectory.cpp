// Evaluates an estimated trajectory against ground truth, both in the TUM RGB-D format
// ("timestamp tx ty tz qx qy qz qw" per line, '#' starts a comment), and prints one
// "key value" line per result:
//   poses.estimated, poses.associated       number of estimated and of associated poses
//   ate.<statistic>_m                       absolute trajectory error
//   rpe.1frame.pairs                        relative pose error over one frame: number of
//   rpe.1frame.translation.<statistic>_m    frame pairs, translation and rotation errors
//   rpe.1frame.rotation.<statistic>_deg
//   rpe.1s.*                                the same over one second
// <statistic> is one of rmse, mean, median, p99 and max. The metrics and statistics are
// defined in trajectory_evaluation.hpp.

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "trajectory_evaluation.hpp"

namespace
{

// Maximum time difference of associated poses in seconds, as in the evaluation tools of the benchmark
const double kMaxTimeDifference = 0.02;

void print(const std::string& prefix, const trajectory_evaluation::ErrorStatistics& statistics, const std::string& unit)
{
    std::cout << prefix << ".rmse_" << unit << " " << statistics.rmse << "\n"
              << prefix << ".mean_" << unit << " " << statistics.mean << "\n"
              << prefix << ".median_" << unit << " " << statistics.median << "\n"
              << prefix << ".p99_" << unit << " " << statistics.p99 << "\n"
              << prefix << ".max_" << unit << " " << statistics.max << "\n";
}

}

int main(int argc, char** argv)
{
    using namespace trajectory_evaluation;
    const std::string usage = "Usage: " + std::string(argv[0]) + " GROUNDTRUTH ESTIMATE";
    if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help"))
    {
        std::cout << usage << "\n";
        return EXIT_SUCCESS;
    }
    if (argc != 3)
    {
        std::cerr << usage << "\n";
        return EXIT_FAILURE;
    }
    try
    {
        const std::vector<StampedPose> groundTruth = readTrajectory(argv[1]);
        const std::vector<StampedPose> estimate = readTrajectory(argv[2]);
        const std::vector<Association> associations = associate(groundTruth, estimate, kMaxTimeDifference);
        const ErrorStatistics ate = absoluteTrajectoryError(groundTruth, estimate, associations);
        const RelativePoseError rpeFrame = relativePoseErrorPerFrame(groundTruth, estimate, associations);
        const RelativePoseError rpeSecond = relativePoseErrorPerInterval(groundTruth, estimate, associations, 1.0);

        std::cout << std::setprecision(9)
                  << "poses.estimated " << estimate.size() << "\n"
                  << "poses.associated " << associations.size() << "\n";
        print("ate", ate, "m");
        std::cout << "rpe.1frame.pairs " << rpeFrame.pairs << "\n";
        print("rpe.1frame.translation", rpeFrame.translation, "m");
        print("rpe.1frame.rotation", rpeFrame.rotation, "deg");
        std::cout << "rpe.1s.pairs " << rpeSecond.pairs << "\n";
        print("rpe.1s.translation", rpeSecond.translation, "m");
        print("rpe.1s.rotation", rpeSecond.rotation, "deg");
        return EXIT_SUCCESS;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
