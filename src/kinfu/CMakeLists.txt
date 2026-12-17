# The reconstruction library: depth maps, TSDF integration and raycasting on an OpenCL device. It
# depends on OpenCL and Eigen only, image input and output are left to the application.
add_library(kinfu STATIC
    kernel_executors.cpp
    opencl_frame.cpp
    raycaster.cpp
    tsdf.cpp
)
target_include_directories(kinfu PUBLIC include)
# The OpenCL sources from which the library builds its programs at run time, compiled into the
# library, so that programs using it need no files of the source tree.
kinfu_embed_kernels(kinfu NAMESPACE kinfu::kernels SOURCES
    kernels/common.cl
    kernels/normal_map.cl
    kernels/raycast_volume.cl
    kernels/tsdf_integration.cl
    kernels/vertex_map.cl
)
target_link_libraries(kinfu PUBLIC OpenCL::OpenCL Eigen3::Eigen)
# The host code uses the OpenCL 1.2 API
target_compile_definitions(kinfu PUBLIC CL_TARGET_OPENCL_VERSION=120)
