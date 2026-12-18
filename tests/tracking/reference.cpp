#include "reference.hpp"

#include <cstddef>

#include "kernels/icp_layout.h"

namespace kinfu::test::reference {

void accumulate(IcpSums& sums, const Eigen::Vector3d& v, const Eigen::Vector3d& vm, const Eigen::Vector3d& nm)
{
    const double r = nm.dot(vm - v);
    Vector6d J;
    J << v.cross(nm), nm;
    std::size_t k = ICP_A;
    for (Eigen::Index a = 0; a < 6; ++a) {
        for (Eigen::Index b = a; b < 6; ++b)
            sums[k++] += J(a) * J(b);
        sums[ICP_B + static_cast<std::size_t>(a)] += J(a) * r;
    }
    sums[ICP_RESIDUAL_SQUARED] += r * r;
    sums[ICP_INLIERS] += 1.;
    sums[ICP_DEPTH] += v.z();
}

} // namespace kinfu::test::reference
