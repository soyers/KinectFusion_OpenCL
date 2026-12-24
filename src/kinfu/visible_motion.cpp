#include "visible_motion.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

namespace kinfu {
namespace {

// Pixels show the same surface within this distance. Unlike in the ICP, the angle between the normals has no limit: it
// would keep the pixels whose two normals are off to the same side, so that their noise would not average out.
constexpr double kMaxDistance = 0.1; // [m]
// Fewer pixels say nothing about a surface
constexpr std::size_t kMinPixels = 64;

Eigen::Vector3d at(std::span<const float> map, std::size_t i)
{
    const std::size_t pixels = map.size() / 3;
    return {map[i], map[i + pixels], map[i + 2 * pixels]};
}

} // namespace

double leastVisibleMotion(std::span<const float> vertices, std::span<const float> normals,
                          std::span<const float> modelVertices, std::span<const float> modelNormals)
{
    using Matrix6 = Eigen::Matrix<double, 6, 6>;
    using Vector6 = Eigen::Matrix<double, 6, 1>;
    if (vertices.size() % 3 != 0 || normals.size() != vertices.size() || modelVertices.size() != vertices.size() ||
        modelNormals.size() != vertices.size())
        throw std::invalid_argument("leastVisibleMotion: the maps must have three components and the same size");

    struct Pixel {
        Eigen::Vector3d point;
        Eigen::Vector3d normal;
        Eigen::Vector3d modelNormal;
    };
    std::vector<Pixel> common;
    common.reserve(vertices.size() / 3);
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < vertices.size() / 3; ++i) {
        const Pixel pixel{at(vertices, i), at(normals, i), at(modelNormals, i)};
        // The first condition is false for NaN
        if ((pixel.point - at(modelVertices, i)).norm() <= kMaxDistance &&
            !std::isnan(pixel.normal.dot(pixel.modelNormal))) {
            common.push_back(pixel);
            centroid += pixel.point;
        }
    }
    if (common.size() < kMinPixels)
        return 0.;
    centroid /= static_cast<double>(common.size());

    // A small motion x = (rotation about the centroid, translation) moves the point p by r x p + t, and by
    // r (p x n) + t n along its normal n. The sums of the squares of both are x^T moved x and x^T seen x.
    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    Matrix6 seen = Matrix6::Zero();
    for (const Pixel& pixel : common) {
        const Eigen::Vector3d p = pixel.point - centroid;
        const auto alongNormal = [&](const Eigen::Vector3d& n) {
            Vector6 row;
            row << p.cross(n), n;
            return row;
        };
        scatter.noalias() += p * p.transpose();
        seen.noalias() += alongNormal(pixel.normal) * alongNormal(pixel.modelNormal).transpose();
    }
    seen = (0.5 * (seen + seen.transpose())).eval();
    Matrix6 moved = Matrix6::Zero();
    moved.topLeftCorner<3, 3>() = scatter.trace() * Eigen::Matrix3d::Identity() - scatter;
    moved.bottomRightCorner<3, 3>() = static_cast<double>(common.size()) * Eigen::Matrix3d::Identity();
    const Eigen::GeneralizedSelfAdjointEigenSolver<Matrix6> solver(seen, moved, Eigen::EigenvaluesOnly);
    // Points on a line have no such share for the rotation about it
    return solver.info() == Eigen::Success && solver.eigenvalues().allFinite() ? solver.eigenvalues()[0] : 0.;
}

} // namespace kinfu
