#include "kinfu/kernel_executors.hpp"

#include "gpu/kernel_arguments.hpp"
#include "kinfu/opencl_check.hpp"

namespace kinfu {

#define WARP_SIZE 64

void calculateVertexMap(OpenclFrame& clFrame, cl_mem& d_vertexMap, cl_mem& d_depthMap, const Eigen::Matrix3f& kInv, cl_float depthTrunc, cl_uint w, cl_uint h)
{
    cl_kernel kernel = clFrame.kernel("vertexMap_kernel");
    cl_command_queue queue = clFrame.queue;

    //Set kernel arguments
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_vertexMap));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_depthMap));
    const cl_float16 kInvArgument = gpu::toFloat16(kInv);
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 2, sizeof(cl_float16), &kInvArgument));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 3, sizeof(cl_float), &depthTrunc));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 4, sizeof(cl_uint), &w));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 5, sizeof(cl_uint), &h));

    // Add kernel to execution queue
    size_t globalSize[3] = {((w + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE , 
                            ((h + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE, 
                            1}; //Pad global size to multiples of warpsize (AMD: 64, NVidia: 32) (requires boundary checks inside kernel)
    CHECK_OPENCL_CALL(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, NULL, 0, NULL, NULL)); 
}

void calculateNormalMap(OpenclFrame& clFrame, cl_mem& d_normalMap, cl_mem& d_vertexMap, cl_float derivativeTrunc, cl_uint w, cl_uint h)
{
    cl_kernel kernel = clFrame.kernel("normalMap_kernel");
    cl_command_queue queue = clFrame.queue;

    //Set kernel arguments
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_normalMap));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_vertexMap));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 2, sizeof(cl_float), &derivativeTrunc));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 3, sizeof(cl_uint), &w));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 4, sizeof(cl_uint), &h));

    // Add kernel to execution queue
    size_t globalSize[3] = {((w + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE , 
                            ((h + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE, 
                            1}; //Pad global size to multiples of warpsize (AMD: 64, NVidia: 32) (requires boundary checks inside kernel)
    CHECK_OPENCL_CALL(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, NULL, 0, NULL, NULL)); 
}

void integrateTSDF(OpenclFrame& clFrame, cl_mem& d_values, cl_mem& d_weights, cl_mem& d_colors, cl_mem& d_depthMap, cl_mem& d_colorImage, const Eigen::Matrix3f& k, const Eigen::Matrix4f& transInv, cl_float maxTrunc, cl_float minTrunc, cl_float maxWeight, cl_uint w, cl_uint h, cl_uint volumeRes, cl_float volumeSize)
{
    cl_kernel kernel = clFrame.kernel("tsdfIntegration_kernel");
    cl_command_queue queue = clFrame.queue;

    //Set kernel arguments
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_values));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_weights));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_colors));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_depthMap));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 4, sizeof(cl_mem), &d_colorImage));
    const cl_float16 kArgument = gpu::toFloat16(k);
    const cl_float16 transInvArgument = gpu::toFloat16(transInv);
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 5, sizeof(cl_float16), &kArgument));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 6, sizeof(cl_float16), &transInvArgument));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 7, sizeof(cl_float), &maxTrunc));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 8, sizeof(cl_float), &minTrunc));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 9, sizeof(cl_float), &maxWeight));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 10, sizeof(cl_uint), &w));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 11, sizeof(cl_uint), &h));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 12, sizeof(cl_uint), &volumeRes));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 13, sizeof(cl_float), &volumeSize));

    // Add kernel to execution queue
    size_t globalSize[3] = {((volumeRes + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE , 
                            ((volumeRes + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE, 
                            ((volumeRes + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE}; //Pad global size to multiples of warpsize (AMD: 64, NVidia: 32) (requires boundary checks inside kernel)
    CHECK_OPENCL_CALL(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, globalSize, NULL, 0, NULL, NULL)); 
}

void raycastTSDF(OpenclFrame& clFrame, cl_mem& d_vertexMap, cl_mem& d_normalMap, cl_mem& d_depthMap, cl_mem& d_colorMap, cl_mem& d_colorsTSDF, cl_mem& d_valuesTSDF, const Eigen::Matrix3f& kInv, const Eigen::Matrix4f& trans, const Eigen::Matrix4f& transInv, cl_uint w, cl_uint h, cl_uint volumeRes, cl_float volumeSize)
{
    cl_kernel kernel = clFrame.kernel("raycastVolume_kernel");
    cl_command_queue queue = clFrame.queue;

    //Set kernel arguments
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_vertexMap));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_normalMap));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_depthMap));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_colorMap));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 4, sizeof(cl_mem), &d_colorsTSDF));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 5, sizeof(cl_mem), &d_valuesTSDF));
    const cl_float16 kInvArgument = gpu::toFloat16(kInv);
    const cl_float16 transArgument = gpu::toFloat16(trans);
    const cl_float16 transInvArgument = gpu::toFloat16(transInv);
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 6, sizeof(cl_float16), &kInvArgument));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 7, sizeof(cl_float16), &transArgument));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 8, sizeof(cl_float16), &transInvArgument));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 9, sizeof(cl_uint), &w));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 10, sizeof(cl_uint), &h));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 11, sizeof(cl_uint), &volumeRes));
    CHECK_OPENCL_CALL(clSetKernelArg(kernel, 12, sizeof(cl_float), &volumeSize));

    // Add kernel to execution queue
    size_t globalSize[3] = {((w + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE , 
                            ((h + (WARP_SIZE - 1)) / WARP_SIZE) * WARP_SIZE, 
                            1}; //Pad global size to multiples of warpsize (AMD: 64, NVidia: 32) (requires boundary checks inside kernel)
    CHECK_OPENCL_CALL(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, NULL, 0, NULL, NULL)); 
}

} // namespace kinfu
