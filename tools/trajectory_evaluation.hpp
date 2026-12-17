#ifndef KINFU_TOOLS_TRAJECTORY_EVALUATION_HPP
#define KINFU_TOOLS_TRAJECTORY_EVALUATION_HPP

// Evaluation of an estimated camera trajectory against ground truth with the metrics of the
// TUM RGB-D benchmark (J. Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems",
// IROS 2012). Poses map camera coordinates to world coordinates; the estimate and the ground
// truth may use different world frames.

#include <cstddef>
#include <istream>
#include <string>
#include <vector>

#include <Eigen/Geometry>

namespace trajectory_evaluation {

struct StampedPose {
    double timestamp;   // seconds
    Eigen::Isometry3d pose;
};

// Reads a trajectory in the TUM format: one pose "timestamp tx ty tz qx qy qz qw" per line,
// blank lines and lines starting with '#' are skipped, quaternions are normalized. Throws
// std::runtime_error naming the line if it does not consist of exactly 8 finite numbers or
// its quaternion is zero.
std::vector<StampedPose> readTrajectory(std::istream& in, const std::string& name);
std::vector<StampedPose> readTrajectory(const std::string& path);

// A ground truth pose and an estimated pose of the same frame
struct Association {
    std::size_t groundTruth;   // index into the ground truth trajectory
    std::size_t estimate;      // index into the estimated trajectory
};

// Pairs poses whose timestamps differ by less than maxDifference seconds. Candidate pairs are
// accepted in the order of increasing time difference and every pose is used at most once.
// The result is sorted by the timestamps of the estimate.
std::vector<Association> associate(const std::vector<StampedPose>& groundTruth,
                                   const std::vector<StampedPose>& estimate,
                                   double maxDifference);

// Statistics of a set of errors, all NaN for an empty set
struct ErrorStatistics {
    double rmse;     // root mean square
    double mean;
    double median;   // mean of the two middle values for an even count
    double p99;      // nearest rank: the smallest error that at least 99 % of the errors do not exceed
    double max;
};

ErrorStatistics errorStatistics(std::vector<double> errors);

// Rotation angle of a rotation matrix in degrees, in [0, 180]
double rotationAngleDegrees(const Eigen::Matrix3d& rotation);

// Absolute trajectory error (ATE): the estimated positions are aligned to the ground truth with
// the rigid transformation (rotation and translation, no scale) that minimizes the sum of the
// squared position errors (Umeyama), the statistics of the remaining position errors are
// returned in meters. Orientations are not compared. Throws std::invalid_argument for less
// than 3 associations.
ErrorStatistics absoluteTrajectoryError(const std::vector<StampedPose>& groundTruth,
                                        const std::vector<StampedPose>& estimate,
                                        const std::vector<Association>& associations);

// Relative pose error (RPE) of pairs of associated frames i < j with ground truth poses Q and
// estimated poses P:
//   E_ij = (Q_i^-1 Q_j)^-1 (P_i^-1 P_j)
// compares the estimated motion from frame i to frame j with the true motion. It does not depend
// on the world frames, so no alignment is needed. The translation error of a pair is the length
// of the translation of E_ij in meters, the rotation error is the rotation angle of E_ij in
// degrees.
struct RelativePoseError {
    std::size_t pairs;
    ErrorStatistics translation;   // meters
    ErrorStatistics rotation;      // degrees
};

// RPE over one frame: every association is paired with the next one
RelativePoseError relativePoseErrorPerFrame(const std::vector<StampedPose>& groundTruth,
                                            const std::vector<StampedPose>& estimate,
                                            const std::vector<Association>& associations);

// RPE over a time interval: every association is paired with the first association whose
// estimate is at least `seconds` later. Associations without such a partner are skipped.
RelativePoseError relativePoseErrorPerInterval(const std::vector<StampedPose>& groundTruth,
                                               const std::vector<StampedPose>& estimate,
                                               const std::vector<Association>& associations, double seconds);

} // namespace trajectory_evaluation

#endif
