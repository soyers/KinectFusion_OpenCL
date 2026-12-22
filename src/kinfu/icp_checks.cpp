#include "icp_checks.hpp"

#include <algorithm>
#include <numbers>

namespace kinfu {

double requiredInliers(const IcpSolverSettings& settings, std::int64_t pixels)
{
    return std::max(static_cast<double>(settings.minInliers), settings.minInlierFraction * static_cast<double>(pixels));
}

TrackingStatus checkPlausibility(const IcpSolverSettings& settings, const Eigen::Isometry3d& T_prev_camera,
                                 double inliers, double validPoints)
{
    const double angle = Eigen::AngleAxisd(T_prev_camera.linear()).angle();
    const double maxAngle = settings.maxRotationDeg * std::numbers::pi / 180.;
    if (!(T_prev_camera.translation().norm() <= settings.maxTranslation && angle <= maxAngle))
        return TrackingStatus::Implausible;
    if (!(inliers >= settings.minInlierRatio * validPoints))
        return TrackingStatus::Implausible;
    return TrackingStatus::Ok;
}

} // namespace kinfu
