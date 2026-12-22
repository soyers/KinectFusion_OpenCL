/* The data that the kernels of the ICP (icp.cl) share with each other and with the host (icp.cpp), in
 * the common subset of OpenCL C 1.2 and C++, hence plain macros and a plain struct.
 *
 * The layout of the per-pixel contribution that icp_reduce sums up and icp_solve unpacks: a
 * correspondence of the transformed current point v with the model point v_m and normal n_m has the
 * point-to-plane residual r = n_m . (v_m - v) and the Jacobian row J = [(v x n_m)^T, n_m^T] with
 * respect to the increment x = (omega, tau) (rotation first). Its contribution to the normal
 * equations A x = b is A += J^T J, b += J^T r.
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

/* Number of work-items whose sums a reduction holds in local memory at once */
#define ICP_LOCAL_SUMS(work_group_size) ((work_group_size) / 4)

/* Pyramid levels, kPyramidLevels of icp_settings.hpp */
#define ICP_LEVELS 3

/* IcpState::status */
#define ICP_OK 0
#define ICP_NOT_ENOUGH_CORRESPONDENCES 1
#define ICP_DIVERGED 2

/* The state of the tracking of a frame, which the iterations hand on to each other. float and int have
 * 4 bytes in both languages, so the struct has no padding and the same layout in both. */
typedef struct {
    float pose[12]; /* T_prev_camera, the rows of (R | t) */
    /* The levels below this one still run, the enqueued iterations of the others return at once: all
     * levels at first, those below a level once it has ended early, none after a failure. */
    int openLevels;
    int status;
    int iterations[ICP_LEVELS]; /* that ran, per level */
    /* Of the last iteration that ran: */
    float sums[ICP_LAYOUT_SIZE];
    float minEigenvalueRatio;  /* smallest to largest eigenvalue of the scaled normal equations */
    int constrainedDirections; /* eigen-directions of the scaled normal equations that were updated */
} IcpState;

#endif
