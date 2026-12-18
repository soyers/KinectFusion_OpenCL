#include "trajectory_evaluation.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace trajectory_evaluation {

namespace {

const double kDegreesPerRadian = 180.0 / 3.14159265358979323846;

// RPE of the given pairs of indices into associations
RelativePoseError relativePoseError(const std::vector<StampedPose>& groundTruth,
                                    const std::vector<StampedPose>& estimate,
                                    const std::vector<Association>& associations,
                                    const std::vector<std::pair<std::size_t, std::size_t>>& pairs)
{
    std::vector<double> translationErrors, rotationErrors;
    for (const auto& [i, j] : pairs) {
        const Eigen::Isometry3d trueMotion =
            groundTruth[associations[i].groundTruth].pose.inverse() * groundTruth[associations[j].groundTruth].pose;
        const Eigen::Isometry3d estimatedMotion =
            estimate[associations[i].estimate].pose.inverse() * estimate[associations[j].estimate].pose;
        const Eigen::Isometry3d error = trueMotion.inverse() * estimatedMotion;
        translationErrors.push_back(error.translation().norm());
        rotationErrors.push_back(rotationAngleDegrees(error.linear()));
    }
    return {pairs.size(), errorStatistics(translationErrors), errorStatistics(rotationErrors)};
}

} // namespace

ErrorStatistics errorStatistics(std::vector<double> errors)
{
    const std::size_t n = errors.size();
    if (n == 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan, nan, nan, nan};
    }

    std::sort(errors.begin(), errors.end());
    double sum = 0.0, squaredSum = 0.0;
    for (const double error : errors) {
        sum += error;
        squaredSum += error * error;
    }
    const double count = static_cast<double>(n);
    const double median = n % 2 == 1 ? errors[n / 2] : 0.5 * (errors[n / 2 - 1] + errors[n / 2]);
    // Rank ceil(0.99 n), counted from 1
    const std::size_t p99Rank = (99 * n + 99) / 100;
    return {std::sqrt(squaredSum / count), sum / count, median, errors[p99Rank - 1], errors.back()};
}

double rotationAngleDegrees(const Eigen::Matrix3d& rotation)
{
    return Eigen::AngleAxisd(rotation).angle() * kDegreesPerRadian;
}

std::vector<StampedPose> readTrajectory(std::istream& in, const std::string& name)
{
    std::vector<StampedPose> trajectory;
    std::string line;
    for (int lineNumber = 1; std::getline(in, line); ++lineNumber) {
        const std::size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#')
            continue;

        const std::string location = name + ":" + std::to_string(lineNumber) + ": ";
        std::istringstream fields(line);
        double values[8];
        for (double& value : values) {
            if (!(fields >> value) || !std::isfinite(value))
                throw std::runtime_error(location + "expected 8 numbers (timestamp tx ty tz qx qy qz qw)");
        }
        std::string extra;
        if (fields >> extra)
            throw std::runtime_error(location + "unexpected text after the pose: " + extra);

        // Eigen expects (w, x, y, z), the file contains (x, y, z, w)
        const Eigen::Quaterniond rotation(values[7], values[4], values[5], values[6]);
        if (!(rotation.norm() > 0.0))
            throw std::runtime_error(location + "the quaternion is zero");
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.linear() = rotation.normalized().toRotationMatrix();
        pose.translation() = Eigen::Vector3d(values[1], values[2], values[3]);
        trajectory.push_back({values[0], pose});
    }
    return trajectory;
}

std::vector<StampedPose> readTrajectory(const std::string& path)
{
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Unable to read " + path);
    return readTrajectory(file, path);
}

std::vector<Association> associate(const std::vector<StampedPose>& groundTruth,
                                   const std::vector<StampedPose>& estimate,
                                   double maxDifference)
{
    struct Candidate {
        double timeDifference;
        Association association;
    };
    std::vector<Candidate> candidates;
    for (std::size_t e = 0; e < estimate.size(); ++e) {
        for (std::size_t g = 0; g < groundTruth.size(); ++g) {
            const double difference = std::abs(estimate[e].timestamp - groundTruth[g].timestamp);
            if (difference < maxDifference)
                candidates.push_back({difference, {g, e}});
        }
    }
    // Ties are broken by the indices, so the result does not depend on the sort implementation
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return std::tie(a.timeDifference, a.association.estimate, a.association.groundTruth) <
               std::tie(b.timeDifference, b.association.estimate, b.association.groundTruth);
    });

    std::vector<bool> groundTruthUsed(groundTruth.size()), estimateUsed(estimate.size());
    std::vector<Association> associations;
    for (const Candidate& candidate : candidates) {
        const Association& a = candidate.association;
        if (groundTruthUsed[a.groundTruth] || estimateUsed[a.estimate])
            continue;
        groundTruthUsed[a.groundTruth] = estimateUsed[a.estimate] = true;
        associations.push_back(a);
    }
    std::sort(associations.begin(), associations.end(), [&estimate](const Association& a, const Association& b) {
        return std::make_pair(estimate[a.estimate].timestamp, a.estimate) <
               std::make_pair(estimate[b.estimate].timestamp, b.estimate);
    });
    return associations;
}

ErrorStatistics absoluteTrajectoryError(const std::vector<StampedPose>& groundTruth,
                                        const std::vector<StampedPose>& estimate,
                                        const std::vector<Association>& associations)
{
    if (associations.size() < 3)
        throw std::invalid_argument("The absolute trajectory error needs at least 3 associated poses");

    const std::size_t n = associations.size();
    Eigen::Matrix3Xd estimated(3, n), truth(3, n);
    for (std::size_t k = 0; k < n; ++k) {
        estimated.col(k) = estimate[associations[k].estimate].pose.translation();
        truth.col(k) = groundTruth[associations[k].groundTruth].pose.translation();
    }
    const Eigen::Matrix4d alignment = Eigen::umeyama(estimated, truth, false);
    const Eigen::Matrix3Xd aligned =
        (alignment.topLeftCorner<3, 3>() * estimated).colwise() + alignment.topRightCorner<3, 1>();

    std::vector<double> errors(n);
    for (std::size_t k = 0; k < n; ++k)
        errors[k] = (aligned.col(k) - truth.col(k)).norm();
    return errorStatistics(errors);
}

RelativePoseError relativePoseErrorPerFrame(const std::vector<StampedPose>& groundTruth,
                                            const std::vector<StampedPose>& estimate,
                                            const std::vector<Association>& associations)
{
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i + 1 < associations.size(); ++i)
        pairs.emplace_back(i, i + 1);
    return relativePoseError(groundTruth, estimate, associations, pairs);
}

RelativePoseError relativePoseErrorPerInterval(const std::vector<StampedPose>& groundTruth,
                                               const std::vector<StampedPose>& estimate,
                                               const std::vector<Association>& associations, double seconds)
{
    const auto timestamp = [&](std::size_t k) { return estimate[associations[k].estimate].timestamp; };
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    std::size_t j = 0;
    for (std::size_t i = 0; i < associations.size(); ++i) {
        j = std::max(j, i + 1);
        while (j < associations.size() && timestamp(j) - timestamp(i) < seconds)
            ++j;
        if (j == associations.size())
            break;
        pairs.emplace_back(i, j);
    }
    return relativePoseError(groundTruth, estimate, associations, pairs);
}

} // namespace trajectory_evaluation
