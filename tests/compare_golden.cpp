// Compares the outputs of an end-to-end run with golden outputs, see golden/README.md.
//
//   compare_golden <golden dir> <output dir>
//
// Both directories contain trajectory.txt (the estimated trajectory in the TUM format) and
// model_agreement.txt (the "Model agreement: ..." line of every frame). The golden directory also
// contains tolerances.txt with the largest allowed differences per frame as "key value" lines:
//   position_m, rotation_deg        of the pose
//   coverage, depth_difference_m    of the model agreement
// A frame whose tracking failed must be marked so in both. The largest differences are printed
// together with the tolerances, the exit code is 0 if all of them are within the tolerances.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "trajectory_evaluation.hpp"

namespace {

std::map<std::string, double> readTolerances(const std::string& path)
{
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Unable to read " + path);
    std::map<std::string, double> tolerances;
    for (std::string line; std::getline(file, line);) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream fields(line);
        std::string key;
        double value = 0.0;
        if (!(fields >> key >> value))
            throw std::runtime_error(path + ": malformed line: " + line);
        tolerances[key] = value;
    }
    return tolerances;
}

double tolerance(const std::map<std::string, double>& tolerances, const std::string& key)
{
    const auto it = tolerances.find(key);
    if (it == tolerances.end())
        throw std::runtime_error("No tolerance for " + key);
    return it->second;
}

struct ModelAgreement {
    bool skipped;   // tracking failed, the frame was not fused
    double coverage;
    double depthDifference;
};

std::vector<ModelAgreement> readModelAgreement(const std::string& path)
{
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Unable to read " + path);
    std::vector<ModelAgreement> frames;
    for (std::string line; std::getline(file, line);) {
        ModelAgreement frame{line == "Model agreement: skipped (tracking failed)", 0.0, 0.0};
        if (!frame.skipped &&
            std::sscanf(line.c_str(), "Model agreement: coverage=%lf mean_abs_depth_diff=%lf", &frame.coverage,
                        &frame.depthDifference) != 2)
            throw std::runtime_error(path + ": unexpected line: " + line);
        frames.push_back(frame);
    }
    return frames;
}

// Prints the largest difference of a quantity and whether it is within its tolerance
bool report(const std::string& quantity, double difference, double tolerance)
{
    const bool ok = difference <= tolerance;
    std::cout << "largest " << quantity << " difference " << difference << " (tolerance " << tolerance << ")"
              << (ok ? "" : " EXCEEDED") << "\n";
    return ok;
}

bool compareTrajectories(const std::string& golden, const std::string& output,
                         const std::map<std::string, double>& tolerances)
{
    const std::vector<trajectory_evaluation::StampedPose> expected =
        trajectory_evaluation::readTrajectory(golden + "/trajectory.txt");
    const std::vector<trajectory_evaluation::StampedPose> actual =
        trajectory_evaluation::readTrajectory(output + "/trajectory.txt");
    if (actual.size() != expected.size()) {
        std::cout << "the trajectory has " << actual.size() << " poses instead of " << expected.size() << "\n";
        return false;
    }
    double position = 0.0, rotation = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (actual[i].timestamp != expected[i].timestamp) {
            std::cout << "pose " << i << " has the timestamp " << actual[i].timestamp << " instead of "
                      << expected[i].timestamp << "\n";
            return false;
        }
        position = std::max(position, (actual[i].pose.translation() - expected[i].pose.translation()).norm());
        const Eigen::Matrix3d relativeRotation = expected[i].pose.linear().transpose() * actual[i].pose.linear();
        rotation = std::max(rotation, trajectory_evaluation::rotationAngleDegrees(relativeRotation));
    }
    const bool positionOk = report("position (m)", position, tolerance(tolerances, "position_m"));
    const bool rotationOk = report("rotation (deg)", rotation, tolerance(tolerances, "rotation_deg"));
    return positionOk && rotationOk;
}

bool compareModelAgreement(const std::string& golden, const std::string& output,
                           const std::map<std::string, double>& tolerances)
{
    const std::vector<ModelAgreement> expected = readModelAgreement(golden + "/model_agreement.txt");
    const std::vector<ModelAgreement> actual = readModelAgreement(output + "/model_agreement.txt");
    if (actual.size() != expected.size()) {
        std::cout << "the model agreement is reported for " << actual.size() << " frames instead of "
                  << expected.size() << "\n";
        return false;
    }
    double coverage = 0.0, depthDifference = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (actual[i].skipped != expected[i].skipped) {
            std::cout << "the tracking of frame " << i << (actual[i].skipped ? " failed" : " succeeded")
                      << ", unlike in the golden run\n";
            return false;
        }
        coverage = std::max(coverage, std::abs(actual[i].coverage - expected[i].coverage));
        depthDifference = std::max(depthDifference, std::abs(actual[i].depthDifference - expected[i].depthDifference));
    }
    const bool coverageOk = report("coverage", coverage, tolerance(tolerances, "coverage"));
    const bool depthOk =
        report("mean absolute depth difference (m)", depthDifference, tolerance(tolerances, "depth_difference_m"));
    return coverageOk && depthOk;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " <golden dir> <output dir>" << std::endl;
        return 2;
    }
    try {
        const std::map<std::string, double> tolerances = readTolerances(std::string(argv[1]) + "/tolerances.txt");
        const bool trajectoryOk = compareTrajectories(argv[1], argv[2], tolerances);
        const bool agreementOk = compareModelAgreement(argv[1], argv[2], tolerances);
        return trajectoryOk && agreementOk ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 2;
    }
}
