# The application: reconstructs TUM RGB-D sequences with the kinfu library, tracking the camera with
# the ICP of OpenCV or following the ground truth poses, and shows or writes the results. Its
# components are a library of their own, so that the tests can use them.
add_library(kinfu_app STATIC
    cpu_icp.cpp
    model_agreement.cpp
    param_provider.cpp
    planar_image.cpp
    tum_dataset.cpp
    viewer.cpp
    volume_slices.cpp
)
target_include_directories(kinfu_app PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kinfu_app PUBLIC
    kinfu
    Boost::program_options
    Eigen3::Eigen
    opencv_core
    opencv_highgui
    opencv_imgcodecs
    opencv_imgproc
    opencv_rgbd
)

add_executable(KinectFusion_OpenCL main.cpp)
target_link_libraries(KinectFusion_OpenCL PRIVATE kinfu_app)
# In the root of the build directory, where the scripts and the documentation expect it
set_target_properties(KinectFusion_OpenCL PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
