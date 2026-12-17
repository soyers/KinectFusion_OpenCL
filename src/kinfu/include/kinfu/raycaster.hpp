#pragma once

#include <CL/cl.h>
#include <Eigen/Core>

#include "kinfu/cl_buffer.hpp"
#include "kinfu/opencl_frame.hpp"
#include "kinfu/tsdf.hpp"

namespace kinfu {

class raycaster
{    
    private:
        OpenclFrame& frame;
        cl_uint w,h;
        clBuffer<cl_float> normalMap;
        clBuffer<cl_float> vertexMap;        
        clBuffer<cl_float> colorMap;
        clBuffer<cl_float> depthMap;
        Eigen::Matrix3f k;
    public:
        raycaster(OpenclFrame& clFrame, cl_uint w, cl_uint h, Eigen::Matrix3f k);
        void raycastVolume(tsdf& tsdfInstance, Eigen::Matrix4f trans);
        clBuffer<cl_float>& normalMapBuffer();
        clBuffer<cl_float>& vertexMapBuffer();
        clBuffer<cl_float>& colorMapBuffer();
        clBuffer<cl_float>& depthMapBuffer();
        ~raycaster();
};

} // namespace kinfu
