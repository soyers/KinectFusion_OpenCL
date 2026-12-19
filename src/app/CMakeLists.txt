# The application: reconstructs TUM RGB-D sequences with the kinfu library, tracking the camera with
# the ICP of the pipeline or of OpenCV or following the ground truth poses, and shows or writes the
# results. Its components are a library of their own, so that the tests can use them.
add_library(kinfu_app STATIC
    camera_tracker.cpp
    cpu_icp.cpp
    depth_image.cpp
    ground_truth_poses.cpp
    model_agreement.cpp
    options.cpp
    planar_image.cpp
    tum_dataset.cpp
    tum_trajectory.cpp
    viewer.cpp
    volume_slices.cpp
)
target_include_directories(kinfu_app PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# The headers use the library, Eigen, the core of OpenCV and its rgbd module (cpu_icp.hpp), the other
# libraries are used by the sources only
target_link_libraries(kinfu_app
    PUBLIC
        kinfu
        Eigen3::Eigen
        opencv_core
        opencv_rgbd
    PRIVATE
        CLI11::CLI11
        opencv_highgui
        opencv_imgcodecs
        opencv_imgproc
)

add_executable(kinect_fusion main.cpp)
target_link_libraries(kinect_fusion PRIVATE kinfu_app)
# In the root of the build directory, where the scripts and the documentation expect it
set_target_properties(kinect_fusion PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
