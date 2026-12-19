# The application: reconstructs TUM RGB-D sequences with the kinfu library, tracking the camera with
# the ICP of the pipeline or following the ground truth poses, and shows or writes the results. Its
# components are a library of their own, so that the tests can use them.
add_library(kinfu_app STATIC
    ground_truth_poses.cpp
    model_agreement.cpp
    options.cpp
    planar_image.cpp
    tum_dataset.cpp
    tum_trajectory.cpp
    volume_slices.cpp
)
target_include_directories(kinfu_app PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# The headers use the library, Eigen and the core of OpenCV, the other libraries are used by the sources
# only
target_link_libraries(kinfu_app
    PUBLIC
        kinfu
        Eigen3::Eigen
        opencv_core
    PRIVATE
        CLI11::CLI11
        opencv_imgcodecs
)

# The windows need highgui. Without them the Viewer refuses to be constructed, so that the program
# still runs with --headless.
if(KINFU_WITH_VIEWER)
    target_sources(kinfu_app PRIVATE viewer.cpp)
    target_link_libraries(kinfu_app PRIVATE opencv_highgui)
else()
    target_sources(kinfu_app PRIVATE viewer_unavailable.cpp)
endif()

add_executable(kinect_fusion main.cpp)
target_link_libraries(kinect_fusion PRIVATE kinfu_app)
# In the root of the build directory, where the scripts and the documentation expect it
set_target_properties(kinect_fusion PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
