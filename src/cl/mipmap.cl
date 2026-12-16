#include "helpers.hpp"

// Gaussian downsampling of a depth map by a factor of two.
// w and h are the dimensions of the next (smaller) pyramid level, the current level is 2w x 2h.
// d_gaussianKernel holds (2*radius+1)^2 weights in row major order.
// Invalid depth values are skipped and the remaining weights are renormalized. If sigmaIcp > 0
// only neighbours whose depth differs less than 3*sigmaIcp from the center depth are used, so
// depth discontinuities are not blurred (as in the KinectFusion paper).
__kernel void mipmap_kernel(__global const float* d_pyrsCurr, __global float* d_pyrsNext, __global const float* d_gaussianKernel, float sigmaIcp, uint radius, uint w, uint h, float truncationThreshold)
{
    // calculate thread indices
    uint idxX = get_global_id(0);
    uint idxY = get_global_id(1);

    // return if thread is out of bounds
    if(idxX >= w || idxY >= h) return;

    uint idx = idxX + w*idxY;
    int wCurr = 2 * (int)w;
    int hCurr = 2 * (int)h;
    int r = (int)radius;

    //Convolution center in the large image
    int centerX = 2 * (int)idxX;
    int centerY = 2 * (int)idxY;
    float centerDepth = d_pyrsCurr[centerX + wCurr * centerY];
    if (!isValidDepth(centerDepth, truncationThreshold)) {
        d_pyrsNext[idx] = NAN;
        return;
    }

    float sum = 0.f;
    float weightSum = 0.f;

    //Apply convolution with gaussian kernel
    for(int dy = -r; dy <= r; ++dy)
    {
        int yIt = centerY + dy;
        if (yIt < 0 || yIt >= hCurr) continue;
        for(int dx = -r; dx <= r; ++dx)
        {
            int xIt = centerX + dx;
            if (xIt < 0 || xIt >= wCurr) continue;
            float depth = d_pyrsCurr[xIt + wCurr * yIt];
            if (!isValidDepth(depth, truncationThreshold)) continue;
            if (sigmaIcp > 0.f && fabs(depth - centerDepth) >= 3.f * sigmaIcp) continue;
            float weight = d_gaussianKernel[(dx + r) + (dy + r) * (2 * r + 1)];
            sum += weight * depth;
            weightSum += weight;
        }
    }

    d_pyrsNext[idx] = weightSum > 0.f ? sum / weightSum : NAN;
}
