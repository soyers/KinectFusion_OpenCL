/* The iterations of the point-to-plane ICP: icp_reduce associates the pixels projectively and sums
 * the normal equations of an iteration, icp_solve solves them and updates the pose. The host enqueues
 * all iterations of a frame at once; they hand the pose on in an IcpState (icp_layout.h), which
 * icp_start initializes and the host reads after the last one. Built by Icp::buildProgram with
 * common.cl and icp_layout.h prepended and -DICP_WG=<work-group size>, a power of two of at least
 * ICP_LAYOUT_SIZE.
 *
 * One launch can track a frame against several models: the last dimension of the launches are the models,
 * whose maps, states and partial sums follow one another.
 *
 * Maps are planar (x components of all pixels, then y, then z, see load3); invalid entries are
 * NaN. Every rejection test is written so that NaN fails it.
 */

/* Adds the contribution of current pixel i (see icp_layout.h) to sums.
 *
 * The current vertex and normal are transformed into the model frame, v = R v_cur + t and
 * n = R n_cur, with the rows (R | t) of the pose in row0..row2, and v is projected into the model
 * image. The pixel is an inlier if both points
 * and normals are valid, v lies in front of the camera and projects into the image,
 * |v - v_m| <= maxDistance and the normals differ by at most the angle whose cosine is
 * minCosAngle.
 *
 * The transformation is written out instead of using transformVector and transformNormal of
 * common.cl, which round differently (a dot product of four components, normalized normals), and
 * the projection rounds with convert_int_rte where the kernels of the reconstruction use
 * floor(x + 0.5f). Unifying either changes the results of the ICP, so it needs new golden outputs.
 */
void accumulatePixel(float* sums, const uint i, __global const float* restrict currentVertices,
                     __global const float* restrict currentNormals, __global const float* restrict modelVertices,
                     __global const float* restrict modelNormals, const uint width, const uint height,
                     const float4 row0, const float4 row1, const float4 row2, const float4 intrinsics,
                     const float maxDistance, const float minCosAngle)
{
    const uint pixels = width * height;
    const float3 vc = load3(currentVertices, i, pixels);
    const float3 nc = load3(currentNormals, i, pixels);
    if (!(vc.z > 0.f) || isnan(nc.x))
        return;
    sums[ICP_VALID] += 1.f;

    const float3 v = (float3)(dot(row0.xyz, vc) + row0.w, dot(row1.xyz, vc) + row1.w, dot(row2.xyz, vc) + row2.w);
    if (!(v.z > 0.f))
        return;
    /* Projection, bounds-checked in float: convert_int_rte of anything outside
     * [-0.5, size - 0.5) would leave the image, and of NaN or huge values is undefined. */
    const float u = intrinsics.x * v.x / v.z + intrinsics.z;
    const float w = intrinsics.y * v.y / v.z + intrinsics.w;
    if (!(u >= -0.5f && u < (float)width - 0.5f && w >= -0.5f && w < (float)height - 0.5f))
        return;
    const uint j = (uint)convert_int_rte(w) * width + (uint)convert_int_rte(u);

    const float3 vm = load3(modelVertices, j, pixels);
    const float3 nm = load3(modelNormals, j, pixels);
    const float3 d = vm - v;
    if (!(dot(d, d) <= maxDistance * maxDistance))
        return;
    const float3 n = (float3)(dot(row0.xyz, nc), dot(row1.xyz, nc), dot(row2.xyz, nc));
    if (!(dot(n, nm) >= minCosAngle))
        return;

    /* J = (c, n_m) with c = v x n_m. Written out with constant indices: Mesa does not unroll a
     * loop over the upper triangle (its inner trip count varies), and the dynamically indexed
     * sums then live in scratch memory instead of registers, which made the reduction three
     * times slower on an AMD iGPU. */
    const float r = dot(nm, d);
    const float3 c = cross(v, nm);
    sums[ICP_A + 0] += c.x * c.x;
    sums[ICP_A + 1] += c.x * c.y;
    sums[ICP_A + 2] += c.x * c.z;
    sums[ICP_A + 3] += c.x * nm.x;
    sums[ICP_A + 4] += c.x * nm.y;
    sums[ICP_A + 5] += c.x * nm.z;
    sums[ICP_A + 6] += c.y * c.y;
    sums[ICP_A + 7] += c.y * c.z;
    sums[ICP_A + 8] += c.y * nm.x;
    sums[ICP_A + 9] += c.y * nm.y;
    sums[ICP_A + 10] += c.y * nm.z;
    sums[ICP_A + 11] += c.z * c.z;
    sums[ICP_A + 12] += c.z * nm.x;
    sums[ICP_A + 13] += c.z * nm.y;
    sums[ICP_A + 14] += c.z * nm.z;
    sums[ICP_A + 15] += nm.x * nm.x;
    sums[ICP_A + 16] += nm.x * nm.y;
    sums[ICP_A + 17] += nm.x * nm.z;
    sums[ICP_A + 18] += nm.y * nm.y;
    sums[ICP_A + 19] += nm.y * nm.z;
    sums[ICP_A + 20] += nm.z * nm.z;
    sums[ICP_B + 0] += c.x * r;
    sums[ICP_B + 1] += c.y * r;
    sums[ICP_B + 2] += c.z * r;
    sums[ICP_B + 3] += nm.x * r;
    sums[ICP_B + 4] += nm.y * r;
    sums[ICP_B + 5] += nm.z * r;
    sums[ICP_RESIDUAL_SQUARED] += r * r;
    sums[ICP_INLIERS] += 1.f;
    sums[ICP_DEPTH] += v.z;
}

/* Starts the tracking of a frame at initialGuess: every level is open and no iteration has run. The
 * first iteration, which always runs, writes the rest of state. */
__kernel void icp_start(const Matrix4 initialGuess, __global IcpState* restrict state)
{
    state += get_global_id(0);
    vstore4(initialGuess.row0, 0, state->pose);
    vstore4(initialGuess.row1, 1, state->pose);
    vstore4(initialGuess.row2, 2, state->pose);
    state->openLevels = ICP_LEVELS;
    state->status = ICP_OK;
    for (int level = 0; level < ICP_LEVELS; ++level)
        state->iterations[level] = 0;
}

/* Sums the contributions of all pixels of one pyramid level at the pose of state, unless the level
 * has ended. Each work-item accumulates a grid-stride subset of the pixels in private memory. The
 * work-group then reduces its sums in local memory and leaves them in
 * partialSums[group * ICP_LAYOUT_SIZE + component] for icp_solve. intrinsics = (fx, fy, cx, cy) of
 * the level. */
__kernel __attribute__((reqd_work_group_size(ICP_WG, 1, 1))) void icp_reduce(
    __global const float* restrict currentVertices, __global const float* restrict currentNormals,
    __global const float* restrict modelVertices, __global const float* restrict modelNormals, const uint width,
    const uint height, const float4 intrinsics, const float maxDistance, const float minCosAngle, const int level,
    __global const IcpState* restrict state, __global float* restrict partialSums)
{
    const uint pixels = width * height;
    const uint model = (uint)get_group_id(1);
    modelVertices += 3 * pixels * model;
    modelNormals += 3 * pixels * model;
    state += model;
    partialSums += model * (uint)get_num_groups(0) * ICP_LAYOUT_SIZE;
    /* Taken by all work-items or by none, so it does not skip a barrier for some of them */
    if (level >= state->openLevels)
        return;

    float sums[ICP_LAYOUT_SIZE];
    for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
        sums[k] = 0.f;

    const float4 row0 = vload4(0, state->pose);
    const float4 row1 = vload4(1, state->pose);
    const float4 row2 = vload4(2, state->pose);
    for (uint i = (uint)get_global_id(0); i < pixels; i += (uint)get_global_size(0))
        accumulatePixel(sums, i, currentVertices, currentNormals, modelVertices, modelNormals, width, height, row0,
                        row1, row2, intrinsics, maxDistance, minCosAngle);

    /* Local memory holds the sums of only ICP_LOCAL_SUMS(ICP_WG) work-items, the first slice of
     * the work-group: the other slices add theirs to it one after the other, then a tree reduces
     * the first slice (log2 of its size barriers). With a quarter of the local memory of a tree
     * over all work-items, more work-groups fit on a compute unit and hide more of the memory
     * latency of the accumulation. */
    __local float partial[ICP_LAYOUT_SIZE][ICP_LOCAL_SUMS(ICP_WG)];
    const int lid = (int)get_local_id(0);
    const int slot = lid % ICP_LOCAL_SUMS(ICP_WG);
    const int slice = lid / ICP_LOCAL_SUMS(ICP_WG);
    for (int s = ICP_WG / ICP_LOCAL_SUMS(ICP_WG) - 1; s > 0; --s) {
        if (slice == s)
            for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
                partial[k][slot] = sums[k];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (slice == 0)
            for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
                sums[k] += partial[k][slot];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (slice == 0)
        for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
            partial[k][slot] = sums[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = ICP_LOCAL_SUMS(ICP_WG) / 2; stride > 0; stride /= 2) {
        if (lid < stride)
            for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
                partial[k][lid] += partial[k][lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < ICP_LAYOUT_SIZE)
        partialSums[get_group_id(0) * ICP_LAYOUT_SIZE + lid] = partial[lid][0];
}

/* Sweeps of the Jacobi iteration, which converges quadratically. For 3000 random matrices with
 * eigenvalue ratios down to 1e-6, computed in float, the largest entry off the diagonal was at most
 * 7e-3 of the largest eigenvalue after 4 sweeps, 1e-5 after 5 and 8e-10 after 6; more sweeps did not
 * change the solution. */
#define JACOBI_SWEEPS 6

/* One rotation of the Jacobi eigenvalue iteration: a <- J^T a J and v <- v J with the rotation J in
 * the plane of the coordinates p < q that makes a[p][q] zero. Uses the upper triangle of a only.
 * Called with constant p and q, so that the arrays are indexed by constants and stay in registers
 * (see accumulatePixel). */
void rotatePair(float a[6][6], float v[6][6], const int p, const int q)
{
    const float apq = a[p][q];
    const float difference = a[q][q] - a[p][p];
    /* The tangent of the smaller angle. A coupling whose square underflows is negligible at the
     * scale of the normal equations and can give a zero denominator for equal diagonal entries. */
    const float t = apq * apq == 0.f ? 0.f
                                     : copysign(2.f, difference) * apq /
                                           (fabs(difference) + sqrt(difference * difference + 4.f * apq * apq));
    const float c = 1.f / sqrt(1.f + t * t);
    const float s = t * c;
    a[p][p] -= t * apq;
    a[q][q] += t * apq;
    a[p][q] = 0.f;
    for (int k = 0; k < 6; ++k) {
        if (k != p && k != q) {
            const float akp = a[min(k, p)][max(k, p)];
            const float akq = a[min(k, q)][max(k, q)];
            a[min(k, p)][max(k, p)] = c * akp - s * akq;
            a[min(k, q)][max(k, q)] = s * akp + c * akq;
        }
        const float vkp = v[k][p];
        const float vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
    }
}

/* The eigenvalues of the symmetric matrix a, whose upper triangle is given and overwritten, on its
 * diagonal and its eigenvectors in the columns of v: cyclic Jacobi iteration, which computes the
 * small eigenvalues to about the rounding of the largest one. */
void eigenDecomposition(float a[6][6], float v[6][6])
{
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            v[i][j] = i == j ? 1.f : 0.f;
    for (int sweep = 0; sweep < JACOBI_SWEEPS; ++sweep) {
        rotatePair(a, v, 0, 1);
        rotatePair(a, v, 0, 2);
        rotatePair(a, v, 0, 3);
        rotatePair(a, v, 0, 4);
        rotatePair(a, v, 0, 5);
        rotatePair(a, v, 1, 2);
        rotatePair(a, v, 1, 3);
        rotatePair(a, v, 1, 4);
        rotatePair(a, v, 1, 5);
        rotatePair(a, v, 2, 3);
        rotatePair(a, v, 2, 4);
        rotatePair(a, v, 2, 5);
        rotatePair(a, v, 3, 4);
        rotatePair(a, v, 3, 5);
        rotatePair(a, v, 4, 5);
    }
}

/* sin(x) / x. By sinpi, because rusticl cannot link sin and cos with the libclc of Ubuntu 26.04. */
float sinc(const float x) { return x == 0.f ? 1.f : sinpi(x * M_1_PI_F) / x; }

/* Exp(omega) p (Rodrigues), as p plus its displacement, so that a small rotation is not lost in the
 * rounding of a rotation matrix */
float3 rotated(const float3 omega, const float3 p)
{
    const float angle = length(omega);
    const float halfSinc = sinc(0.5f * angle);
    const float3 w = cross(omega, p);
    return p + (sinc(angle) * w + 0.5f * halfSinc * halfSinc * cross(omega, w));
}

/* pose <- [Exp(omega) | tau] pose for the rows (R | t) of the pose: R <- Exp(omega) R and
 * t <- Exp(omega) t + tau, the update that the linearization of accumulatePixel assumes. Every update
 * moves R off SO(3) by its rounding only; the host re-orthonormalizes the final pose. */
bool updatePose(__global float* pose, const float3 omega, const float3 tau)
{
    const float4 row0 = vload4(0, pose);
    const float4 row1 = vload4(1, pose);
    const float4 row2 = vload4(2, pose);
    const float3 x = rotated(omega, (float3)(row0.x, row1.x, row2.x));
    const float3 y = rotated(omega, (float3)(row0.y, row1.y, row2.y));
    const float3 z = rotated(omega, (float3)(row0.z, row1.z, row2.z));
    const float3 t = rotated(omega, (float3)(row0.w, row1.w, row2.w)) + tau;
    if (!all(isfinite(x)) || !all(isfinite(y)) || !all(isfinite(z)) || !all(isfinite(t)))
        return false;
    vstore4((float4)(x.x, y.x, z.x, t.x), 0, pose);
    vstore4((float4)(x.y, y.y, z.y, t.y), 1, pose);
    vstore4((float4)(x.z, y.z, z.z, t.z), 2, pose);
    return true;
}

/* Solves the normal equations A x = b of the sums of an iteration, applies the update
 * x = (omega, tau) to the pose of state and writes the statistics of the solution. Returns the
 * displacement |S x| of the update [m], see below. A non-finite result signals failure and leaves
 * the pose unchanged.
 *
 * The rotation block of A has units of m^2, the translation block is dimensionless. Scaling with the
 * mean inlier depth L, S = diag(L, L, L, 1, 1, 1), A_s = S^-1 A S^-1 and b_s = S^-1 b, makes the
 * eigenvalues comparable: the unknown S x = (L omega, tau) is the displacement at the scene's depth
 * for both blocks. The update is the solution of A_s y = b_s restricted to the eigen-directions with
 * eigenvalues above degeneracyThreshold times the largest one, x = S^-1 y: the data constrain the
 * others too weakly, so their update would be dominated by noise.
 *
 * In float, because not every device has double (the integrated AMD GPUs under rusticl do not). That
 * is enough: an update is exact to a fraction of its own size, the next iteration corrects the rest,
 * and the eigenvalues are exact to a few 1e-7 of the largest one, so that the rounding decides only
 * about a direction within about 1% of the default threshold of 1e-4. The products do not overflow: the
 * entries of A_s are at most about the number of inliers times the squared ratio of the largest depth
 * to L. */
float solveNormalEquations(const float* sums, const float degeneracyThreshold, __global IcpState* restrict state)
{
    for (int k = 0; k < ICP_LAYOUT_SIZE; ++k)
        if (!isfinite(sums[k]))
            return NAN;

    const float inverseDepth = sums[ICP_INLIERS] / sums[ICP_DEPTH];
    const float scale[6] = {inverseDepth, inverseDepth, inverseDepth, 1.f, 1.f, 1.f};
    float a[6][6];
    float b[6];
    /* Both loops run over all six coordinates: Mesa does not unroll an inner loop from i on, and the
     * arrays then live in scratch memory (see accumulatePixel) */
    for (int i = 0; i < 6; ++i) {
        const int row = ICP_A + i * (11 - i) / 2; /* a[i][j] is the sum row + j, for j >= i */
        for (int j = 0; j < 6; ++j)
            a[i][j] = j < i ? 0.f : scale[i] * sums[row + j] * scale[j];
        b[i] = scale[i] * sums[ICP_B + i];
    }

    float v[6][6];
    eigenDecomposition(a, v);
    float lambdaMin = a[0][0];
    float lambdaMax = a[0][0];
    /* Tested here, because fmin and fmax ignore a NaN and the threshold leaves its direction out */
    for (int i = 0; i < 6; ++i) {
        if (!isfinite(a[i][i]) || !isfinite(b[i]))
            return NAN;
        lambdaMin = fmin(lambdaMin, a[i][i]);
        lambdaMax = fmax(lambdaMax, a[i][i]);
    }
    float y[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int constrainedDirections = 0;
    for (int i = 0; i < 6; ++i) {
        if (a[i][i] > degeneracyThreshold * lambdaMax) {
            float projection = 0.f;
            for (int j = 0; j < 6; ++j)
                projection += v[j][i] * b[j];
            for (int j = 0; j < 6; ++j)
                y[j] += projection / a[i][i] * v[j][i];
            ++constrainedDirections;
        }
    }
    const float3 omega = inverseDepth * (float3)(y[0], y[1], y[2]);
    const float3 tau = (float3)(y[3], y[4], y[5]);
    const float displacement = sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + dot(tau, tau));
    if (!isfinite(displacement))
        return displacement;
    if (!all(isfinite(omega)) || !updatePose(state->pose, omega, tau))
        return NAN;
    state->minEigenvalueRatio = lambdaMax > 0.f ? lambdaMin / lambdaMax : 0.f;
    state->constrainedDirections = constrainedDirections;
    return displacement;
}

/* The work-group of icp_solve as rows of work-items, one per component of the sums (rounded up to a
 * power of two, so that the rows fill the work-group) */
#define ICP_SUM_COLUMNS 32
#define ICP_SUM_ROWS (ICP_WG / ICP_SUM_COLUMNS)
#if ICP_SUM_COLUMNS < ICP_LAYOUT_SIZE
#error "icp_solve needs a work-item per component of the sums"
#endif

/* Ends an iteration of icp_reduce on a pyramid level, unless the level has ended before it: adds up
 * the partial sums of the groups work-groups, solves the normal equations and updates the pose of
 * state. The tracking of the frame ends with ICP_NOT_ENOUGH_CORRESPONDENCES for fewer than minInliers
 * inliers and with ICP_DIVERGED for a solution that is not finite; the level ends once an update moves
 * the scene by less than minUpdate. A single work-group for each model, whose first work-item solves. */
__kernel __attribute__((reqd_work_group_size(ICP_WG, 1, 1))) void icp_solve(
    __global const float* restrict partialSums, const uint groups, const int level, const float minInliers,
    const float degeneracyThreshold, const float minUpdate, __global IcpState* restrict state)
{
    const uint model = (uint)get_group_id(1);
    state += model;
    partialSums += model * groups * ICP_LAYOUT_SIZE;
    if (level >= state->openLevels)
        return;

    /* A row of work-items for each of ICP_SUM_ROWS interleaved subsets of the work-groups, in which
     * work-item k adds up component k. A tree like that of icp_reduce would pass a dozen barriers for a
     * few additions per work-item. */
    __local float partial[ICP_SUM_ROWS][ICP_SUM_COLUMNS];
    const uint column = (uint)get_local_id(0) % ICP_SUM_COLUMNS;
    const uint row = (uint)get_local_id(0) / ICP_SUM_COLUMNS;
    float sum = 0.f;
    if (column < ICP_LAYOUT_SIZE)
        for (uint group = row; group < groups; group += ICP_SUM_ROWS)
            sum += partialSums[group * ICP_LAYOUT_SIZE + column];
    partial[row][column] = sum;
    /* The global fence: every work-item has read openLevels before the first one changes it */
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (get_local_id(0) != 0)
        return;

    float sums[ICP_LAYOUT_SIZE];
    for (int k = 0; k < ICP_LAYOUT_SIZE; ++k) {
        sums[k] = 0.f;
        for (int r = 0; r < ICP_SUM_ROWS; ++r)
            sums[k] += partial[r][k];
        state->sums[k] = sums[k];
    }
    state->iterations[level] += 1;
    state->minEigenvalueRatio = 0.f;
    state->constrainedDirections = 0;
    if (!(sums[ICP_INLIERS] >= minInliers)) {
        state->status = ICP_NOT_ENOUGH_CORRESPONDENCES;
        state->openLevels = 0;
        return;
    }
    const float displacement = solveNormalEquations(sums, degeneracyThreshold, state);
    if (!isfinite(displacement)) {
        state->status = ICP_DIVERGED;
        state->openLevels = 0;
    } else if (displacement < minUpdate) {
        state->openLevels = level;
    }
}
