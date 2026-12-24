# The reconstruction library: input conversion, the preprocessing and the ICP of the tracking, TSDF
# integration and raycasting on an OpenCL device. It depends on OpenCL and Eigen only, reading and
# showing images is left to the application.
add_library(kinfu STATIC
    camera.cpp
    color_consistency.cpp
    depth_consistency.cpp
    gpu/buffer.cpp
    gpu/device.cpp
    gpu/error.cpp
    gpu/kernel_arguments.cpp
    gpu/launch.cpp
    gpu/program.cpp
    gpu/stopwatch.cpp
    icp.cpp
    icp_checks.cpp
    input_frame.cpp
    pipeline.cpp
    pose.cpp
    preprocessing.cpp
    raycaster.cpp
    relocalizer.cpp
    tsdf_volume.cpp
    vertex_normal_pyramid.cpp
    viewpoints.cpp
    visible_motion.cpp
)
# Public headers in include, private ones next to the sources
target_include_directories(kinfu PUBLIC include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# The OpenCL sources from which the library builds its programs at run time, compiled into the
# library, so that programs using it need no files of the source tree.
kinfu_embed_kernels(kinfu NAMESPACE kinfu::kernels SOURCES
    kernels/common.cl
    kernels/icp.cl
    kernels/icp_layout.h
    kernels/input_frame.cl
    kernels/preprocessing.cl
    kernels/raycast_volume.cl
    kernels/tsdf_integration.cl
)
target_link_libraries(kinfu PUBLIC OpenCL::OpenCL OpenCL::HeadersCpp Eigen3::Eigen)
# Stricter warnings than for the rest of the project, as in the tracking core: implicit narrowing
# and shadowed names are errors in the library
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(kinfu PRIVATE -Wshadow -Wconversion)
endif()
# The host code uses the OpenCL 1.2 API through the C++ bindings, which report errors as exceptions
target_compile_definitions(kinfu PUBLIC
    CL_HPP_TARGET_OPENCL_VERSION=120
    CL_HPP_MINIMUM_OPENCL_VERSION=120
    CL_HPP_ENABLE_EXCEPTIONS
)
