/* Layout of the per-pixel contribution that the ICP reduction (icp.cl) sums up and the host
 * unpacks (icp_solver.cpp). Shared by OpenCL C 1.2 and C++, hence plain macros.
 *
 * A correspondence of the transformed current point v with the model point v_m and normal n_m
 * has the point-to-plane residual r = n_m . (v_m - v) and the Jacobian row
 * J = [(v x n_m)^T, n_m^T] with respect to the increment x = (omega, tau) (rotation first).
 * Its contribution to the normal equations A x = b is A += J^T J, b += J^T r.
 */
#ifndef KINFU_KERNELS_ICP_LAYOUT_H
#define KINFU_KERNELS_ICP_LAYOUT_H

/* 21 entries: J_i J_j for 0 <= i <= j < 6, row by row: (0,0) (0,1) .. (0,5) (1,1) .. (5,5) */
#define ICP_A 0
/* 6 entries: J_i r */
#define ICP_B 21
/* r^2 */
#define ICP_RESIDUAL_SQUARED 27
/* 1 per inlier */
#define ICP_INLIERS 28
/* v.z of the inlier, for the mean depth that scales the rotation block of the solver */
#define ICP_DEPTH 29
/* 1 per current pixel with valid vertex and normal, inlier or not: denominator of the inlier ratio */
#define ICP_VALID 30
#define ICP_LAYOUT_SIZE 31

/* Number of work-items whose sums icp_reduce holds in local memory at once */
#define ICP_LOCAL_SUMS(work_group_size) ((work_group_size) / 4)

#endif
