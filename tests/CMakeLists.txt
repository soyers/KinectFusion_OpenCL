find_package(GTest REQUIRED)
include(GoogleTest)

# Timeouts of the tests in seconds. Every test has one, so that KINFU_TEST_TIMEOUT limits all of them:
# ctest --timeout applies only to tests without a timeout of their own.
function(kinfu_timeout variable seconds)
    if(KINFU_TEST_TIMEOUT AND KINFU_TEST_TIMEOUT LESS seconds)
        set(seconds ${KINFU_TEST_TIMEOUT})
    endif()
    set(${variable} ${seconds} PARENT_SCOPE)
endfunction()
kinfu_timeout(shortTimeout 60)
kinfu_timeout(mediumTimeout 300)
kinfu_timeout(longTimeout 600)
# gtest_discover_tests lists the tests of an executable before CTest runs them. Its default limit of
# 5 s was exceeded on a loaded machine.
set(discoveryTimeout 60)

# A sanitizer report fails a test through the exit code, which CTest ignores for tests with a
# PASS_REGULAR_EXPRESSION, so the tests below fail on the report itself.
set(SANITIZER_REPORT "ERROR: [A-Za-z]+Sanitizer|runtime error:")

# Host only unit tests of the library
add_executable(kinfu_library_tests test_color_consistency.cpp test_depth_consistency.cpp test_pose.cpp
               test_viewpoints.cpp test_visible_motion.cpp)
target_link_libraries(kinfu_library_tests PRIVATE kinfu GTest::gtest_main)
# The private headers of the library
target_include_directories(kinfu_library_tests PRIVATE $<TARGET_PROPERTY:kinfu,SOURCE_DIR>)
gtest_discover_tests(kinfu_library_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${shortTimeout} LABELS host)

add_executable(kinfu_trajectory_tests test_trajectory.cpp)
target_link_libraries(kinfu_trajectory_tests PRIVATE kinfu_trajectory_evaluation GTest::gtest_main)
gtest_discover_tests(kinfu_trajectory_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${shortTimeout} LABELS host)

# Tests of the GPU layer and the components of the reconstruction with their kernels, they need an
# OpenCL device (PoCL in CI)
add_executable(kinfu_kernel_tests test_gpu.cpp test_components.cpp test_kernel_helpers.cpp)
target_link_libraries(kinfu_kernel_tests PRIVATE kinfu GTest::gtest_main)
# The private headers of the library (gpu/*.hpp)
target_include_directories(kinfu_kernel_tests PRIVATE $<TARGET_PROPERTY:kinfu,SOURCE_DIR>)
# The device functions of the kernels and the test kernels that evaluate them
kinfu_embed_kernels(kinfu_kernel_tests NAMESPACE kinfu::test::kernels BASE_DIR ${PROJECT_SOURCE_DIR} SOURCES
    ${PROJECT_SOURCE_DIR}/src/kinfu/kernels/common.cl
    ${PROJECT_SOURCE_DIR}/src/kinfu/kernels/raycast_volume.cl
    kernel_helpers.cl
)
gtest_discover_tests(kinfu_kernel_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${mediumTimeout} LABELS opencl)

# Tests of the OpenCL tracking core and of the noise model of the synthetic scene, see
# tracking/CMakeLists.txt; the tests that render the scene need OpenCV
add_subdirectory(tracking)

# The golden comparison has to detect differences, not only accept equal outputs. The test runs it on
# outputs of its own, not on golden outputs of the end-to-end tests, and expects it to exit with 1,
# which is also the exit code of a sanitizer report, so it fails on the report itself.
add_executable(compare_golden compare_golden.cpp)
target_link_libraries(compare_golden PRIVATE kinfu_trajectory_evaluation)
add_test(NAME golden.detects_differences
    COMMAND ${CMAKE_COMMAND}
        -DCOMPARE_GOLDEN=$<TARGET_FILE:compare_golden>
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/golden_detects_differences
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_compare_golden.cmake)
set_tests_properties(golden.detects_differences PROPERTIES
    FAIL_REGULAR_EXPRESSION "${SANITIZER_REPORT}" TIMEOUT ${shortTimeout} LABELS e2e)

# The comparison of benchmark runs, on generated benchmark outputs
add_test(NAME benchmark.compare
    COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/test_compare_benchmark.sh ${PROJECT_SOURCE_DIR}/tools/compare_benchmark.sh
            ${PROJECT_BINARY_DIR} ${CMAKE_CURRENT_BINARY_DIR}/benchmark_compare)
set_tests_properties(benchmark.compare PROPERTIES TIMEOUT ${mediumTimeout} LABELS scripts)

# Dataset download and association scripts
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME scripts.dataset COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/test_dataset_scripts.py)
    set_tests_properties(scripts.dataset PROPERTIES TIMEOUT ${shortTimeout} LABELS scripts)
endif()

# The tests below need the application and OpenCV
if(NOT KINFU_BUILD_APP)
    return()
endif()

# Host only unit tests of the application
add_executable(kinfu_host_tests test_ground_truth_poses.cpp test_host.cpp)
target_link_libraries(kinfu_host_tests PRIVATE kinfu_app kinfu_trajectory_evaluation opencv_imgcodecs GTest::gtest_main)
gtest_discover_tests(kinfu_host_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${shortTimeout} LABELS host)

# Tests of the pipeline on an analytic scene, rendered with OpenCV
add_executable(kinfu_pipeline_tests test_pipeline.cpp test_relocalization.cpp test_relocalizer.cpp)
target_link_libraries(kinfu_pipeline_tests PRIVATE kinfu_app opencv_imgproc GTest::gtest_main)
# The private headers of the library (relocalizer.hpp)
target_include_directories(kinfu_pipeline_tests PRIVATE $<TARGET_PROPERTY:kinfu,SOURCE_DIR>)
gtest_discover_tests(kinfu_pipeline_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${mediumTimeout} LABELS opencl)

# End to end tests of the executable on synthetic TUM sequences
add_executable(make_synthetic_tum make_synthetic_tum.cpp)
target_link_libraries(make_synthetic_tum PRIVATE Eigen3::Eigen opencv_core opencv_imgcodecs)

add_test(NAME e2e.generate_dataset COMMAND make_synthetic_tum ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum 6)
set_tests_properties(e2e.generate_dataset PROPERTIES FIXTURES_SETUP synthetic_tum TIMEOUT ${longTimeout} LABELS e2e)
add_test(NAME e2e.generate_untrackable_dataset
         COMMAND make_synthetic_tum ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_untrackable 6 --untrackable-frame 3)
set_tests_properties(e2e.generate_untrackable_dataset PROPERTIES
    FIXTURES_SETUP synthetic_tum_untrackable TIMEOUT ${longTimeout} LABELS e2e)
add_test(NAME e2e.generate_resized_dataset
         COMMAND make_synthetic_tum ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_resized 6 --resized-frame 3)
set_tests_properties(e2e.generate_resized_dataset PROPERTIES
    FIXTURES_SETUP synthetic_tum_resized TIMEOUT ${longTimeout} LABELS e2e)
add_test(NAME e2e.generate_millimetre_dataset
         COMMAND make_synthetic_tum ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_millimetres 6 --depth-scale 1000)
set_tests_properties(e2e.generate_millimetre_dataset PROPERTIES
    FIXTURES_SETUP synthetic_tum_millimetres TIMEOUT ${longTimeout} LABELS e2e)
add_test(NAME e2e.generate_sparse_start_dataset
         COMMAND make_synthetic_tum ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_sparse_start 6 --empty-frame 0
                 --sparse-frame 1)
set_tests_properties(e2e.generate_sparse_start_dataset PROPERTIES
    FIXTURES_SETUP synthetic_tum_sparse_start TIMEOUT ${longTimeout} LABELS e2e)
add_test(NAME e2e.generate_dataset_turned
         COMMAND make_synthetic_tum ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_turned 6 --turned-frame 3
                 --scene clutter)
set_tests_properties(e2e.generate_dataset_turned PROPERTIES
    FIXTURES_SETUP synthetic_tum_turned TIMEOUT ${longTimeout} LABELS e2e)

add_test(NAME e2e.help COMMAND kinect_fusion --help)
set_tests_properties(e2e.help PROPERTIES
    PASS_REGULAR_EXPRESSION "--tracker TEXT:{gt,opencl}" FAIL_REGULAR_EXPRESSION "${SANITIZER_REPORT}"
    TIMEOUT ${shortTimeout} LABELS e2e)

# Checks the error message instead of WILL_FAIL, which would also pass a run aborted by a
# sanitizer. main prints the message only right before it returns 1.
add_test(NAME e2e.missing_dataset_fails COMMAND kinect_fusion --headless --input ${CMAKE_CURRENT_BINARY_DIR}/does_not_exist)
set_tests_properties(e2e.missing_dataset_fails PROPERTIES
    PASS_REGULAR_EXPRESSION "Error: Unable to read input file" FAIL_REGULAR_EXPRESSION "${SANITIZER_REPORT}"
    TIMEOUT ${shortTimeout} LABELS e2e)

# A run meant for a particular device must not fall back to another one
add_test(NAME e2e.unknown_device_fails
         COMMAND kinect_fusion --headless --input ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum
                 --opencl-device "no such device")
set_tests_properties(e2e.unknown_device_fails PROPERTIES
    FIXTURES_REQUIRED synthetic_tum
    PASS_REGULAR_EXPRESSION "Error: No OpenCL device name contains \"no such device\""
    FAIL_REGULAR_EXPRESSION "${SANITIZER_REPORT}"
    TIMEOUT ${shortTimeout}
    LABELS e2e)

# Without the viewer the program refuses to open windows, and every other test passes --headless
if(NOT KINFU_WITH_VIEWER)
    add_test(NAME e2e.viewer_unavailable_fails
             COMMAND kinect_fusion --input ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum)
    set_tests_properties(e2e.viewer_unavailable_fails PROPERTIES
        FIXTURES_REQUIRED synthetic_tum
        PASS_REGULAR_EXPRESSION "Error: kinect_fusion was built without the viewer \\(KINFU_WITH_VIEWER=OFF\\): run it with --headless"
        FAIL_REGULAR_EXPRESSION "${SANITIZER_REPORT}"
        TIMEOUT ${shortTimeout}
        LABELS e2e)
endif()

# Runs the executable on a generated sequence and checks the result with run_e2e.cmake:
#   add_e2e_test(<name> DATASET <dataset> TRACKER gt|opencl MAX_ATE <ATE RMSE limit in m>
#                MAX_RPE_TRANSLATION <RPE (1 frame) translation RMSE limit in m>
#                MAX_RPE_ROTATION <RPE (1 frame) rotation RMSE limit in degrees>
#                [TRACKING_FAILURES <frames whose tracking must fail>...]
#                [RELOCALIZED_FRAMES <frames whose camera must be found in the volume after a failure>...]
#                [DISCARDED_PLACEMENTS <frames after which the placement of the volume is discarded>...]
#                [FIRST_POSE <the first frame in the trajectory>] [OPTIONS <options>...] [GOLDEN])
# OPTIONS are passed to the executable in addition to those of run_e2e.cmake. GOLDEN compares the
# outputs with the golden outputs in golden/<name>.
function(add_e2e_test name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "GOLDEN"
                          "DATASET;TRACKER;MAX_ATE;MAX_RPE_TRANSLATION;MAX_RPE_ROTATION;FIRST_POSE"
                          "TRACKING_FAILURES;RELOCALIZED_FRAMES;DISCARDED_PLACEMENTS;OPTIONS")
    set(golden "")
    if(arg_GOLDEN)
        set(golden -DCOMPARE_GOLDEN=$<TARGET_FILE:compare_golden> -DGOLDEN_DIR=${CMAKE_CURRENT_SOURCE_DIR}/golden/${name})
    endif()
    add_test(NAME e2e.${name}
        COMMAND ${CMAKE_COMMAND}
            -DEXE=$<TARGET_FILE:kinect_fusion>
            -DEVALUATE=$<TARGET_FILE:kinfu_evaluate_trajectory>
            -DDATASET=${CMAKE_CURRENT_BINARY_DIR}/${arg_DATASET}
            -DTRACKER=${arg_TRACKER}
            -DVOLUME_RES=192
            -DVOLUME_SIZE=3
            -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/e2e_${name}
            -DMIN_COVERAGE=0.99
            -DMAX_DEPTH_DIFF=0.005
            -DMAX_ATE=${arg_MAX_ATE}
            -DMAX_RPE_TRANSLATION=${arg_MAX_RPE_TRANSLATION}
            -DMAX_RPE_ROTATION=${arg_MAX_RPE_ROTATION}
            "-DTRACKING_FAILURES=${arg_TRACKING_FAILURES}"
            "-DRELOCALIZED_FRAMES=${arg_RELOCALIZED_FRAMES}"
            "-DDISCARDED_PLACEMENTS=${arg_DISCARDED_PLACEMENTS}"
            "-DFIRST_POSE=${arg_FIRST_POSE}"
            "-DOPTIONS=${arg_OPTIONS}"
            ${golden}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_e2e.cmake)
    set_tests_properties(e2e.${name} PROPERTIES FIXTURES_REQUIRED ${arg_DATASET} TIMEOUT ${longTimeout} LABELS e2e)
endfunction()

# Limits with a margin over the values measured with PoCL. In ground truth mode the poses are the
# ground truth up to the rounding of double (ATE 4.1e-13 m, RPE 1.7e-16 m and 3.4e-14 degrees);
# poses rounded to float on their way would give an ATE of about 6e-8 m.
add_e2e_test(groundtruth DATASET synthetic_tum TRACKER gt MAX_ATE 1e-9 MAX_RPE_TRANSLATION 1e-9 MAX_RPE_ROTATION 1e-7
             GOLDEN)
# The depth scale reaches the upload of the frames and the depth that the model agreement reads: with
# another one, the scene would be scaled and the model would not agree with the ground truth poses.
add_e2e_test(groundtruth_depth_scale DATASET synthetic_tum_millimetres TRACKER gt
             MAX_ATE 1e-9 MAX_RPE_TRANSLATION 1e-9 MAX_RPE_ROTATION 1e-7 OPTIONS --depth-scale 1000)

# The ICP of the pipeline tracks the noise-free sequence with an ATE of 3.5e-5 m and an RPE of 5.7e-5 m
# and 0.013 degrees, the sequence with an untrackable frame, for which it finds no correspondences, with
# 3.8e-5 m, 6.4e-5 m and 0.015 degrees, and the sequence with depths in millimetres with 2.7e-5 m,
# 2.9e-5 m and 0.008 degrees (PoCL). The limits are about three times the largest of these errors. The
# golden outputs of the first two pin the tracking much closer (see golden/README.md).
set(openclLimits MAX_ATE 1.2e-4 MAX_RPE_TRANSLATION 2e-4 MAX_RPE_ROTATION 0.045)
add_e2e_test(opencl DATASET synthetic_tum TRACKER opencl ${openclLimits} GOLDEN)
# A frame whose tracking fails must not be fused, the following frames are tracked as before
add_e2e_test(opencl_tracking_failure DATASET synthetic_tum_untrackable TRACKER opencl ${openclLimits} TRACKING_FAILURES 3
             GOLDEN)
# The camera turns by 20 degrees for one frame, there and back too far for the tracking: it is found in the
# volume both times. Without the search, the frame is lost, and the next one is tracked from the pose before it.
add_e2e_test(opencl_relocalization DATASET synthetic_tum_turned TRACKER opencl ${openclLimits}
             RELOCALIZED_FRAMES 3 4)
add_e2e_test(opencl_no_relocalization DATASET synthetic_tum_turned TRACKER opencl ${openclLimits} TRACKING_FAILURES 3
             OPTIONS --no-relocalization)
add_e2e_test(opencl_depth_scale DATASET synthetic_tum_millimetres TRACKER opencl ${openclLimits}
             OPTIONS --depth-scale 1000)

# A sequence that starts with an empty frame and a frame whose valid depths fill only 4% of the
# image. Frame 1 places the volume (see Pipeline::processFrame). With the ground truth, the poses of
# the later frames are given in that volume, which confirms the placement, and the trajectory starts
# with frame 1. The ICP of the pipeline cannot track the complete frame 2 against the model predicted
# from frame 1 (Implausible on PoCL with 4763 inliers among 302764 valid points, a sixth of the
# inlier ratio of 0.1 that it needs). Frame 2 has enough valid depths to place the volume and no
# frame has been tracked successfully yet, so its failure discards the placement. Frame 3 places
# the volume again and starts the trajectory. Frame 4 has inliers for at least 10% of all pixels
# and confirms the placement.
add_e2e_test(groundtruth_sparse_start DATASET synthetic_tum_sparse_start TRACKER gt
             MAX_ATE 1e-9 MAX_RPE_TRANSLATION 1e-9 MAX_RPE_ROTATION 1e-7 TRACKING_FAILURES 0 FIRST_POSE 1)
add_e2e_test(opencl_sparse_start DATASET synthetic_tum_sparse_start TRACKER opencl ${openclLimits}
             TRACKING_FAILURES 0 2 DISCARDED_PLACEMENTS 2 FIRST_POSE 3)

# The pipeline is set up for the image size of the first frame. A frame of another size stops the
# run with every tracker; the ICP must not count it as a tracking failure.
string(CONCAT resizedFrameError "Error: Frame 3 has 320 x 240 pixels, the first frame 640 x 480: "
              "all frames of a sequence must have the same size")
foreach(tracker gt opencl)
    add_test(NAME e2e.resized_frame_fails_tracker_${tracker}
             COMMAND kinect_fusion --headless --input ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_resized
                     --tracker ${tracker} --volume-res 32)
    set_tests_properties(e2e.resized_frame_fails_tracker_${tracker} PROPERTIES
        FIXTURES_REQUIRED synthetic_tum_resized
        PASS_REGULAR_EXPRESSION "${resizedFrameError}"
        FAIL_REGULAR_EXPRESSION "${SANITIZER_REPORT}"
        TIMEOUT ${mediumTimeout}
        LABELS e2e)
endforeach()

# A copy of the executable runs anywhere, the OpenCL programs are compiled into it
add_test(NAME e2e.relocated_executable
    COMMAND ${CMAKE_COMMAND}
        -DEXE=$<TARGET_FILE:kinect_fusion>
        -DDATASET=${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/e2e_relocated_executable
        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_relocated.cmake)
set_tests_properties(e2e.relocated_executable PROPERTIES
    FIXTURES_REQUIRED synthetic_tum TIMEOUT ${mediumTimeout} LABELS e2e)

# The generated sequence is the input of the golden outputs. make_synthetic_tum is built with the
# toolchain under test, which can change the sequence, so it is checked against reference values
# (see golden/README.md).
add_executable(check_synthetic_tum check_synthetic_tum.cpp)
target_link_libraries(check_synthetic_tum PRIVATE opencv_core opencv_imgcodecs)
add_test(NAME golden.dataset
         COMMAND check_synthetic_tum ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum ${CMAKE_CURRENT_SOURCE_DIR}/golden/synthetic_tum)
set_tests_properties(golden.dataset PROPERTIES FIXTURES_REQUIRED synthetic_tum TIMEOUT ${shortTimeout} LABELS e2e)
add_test(NAME golden.dataset_detects_differences
    COMMAND ${CMAKE_COMMAND}
        -DCHECK=$<TARGET_FILE:check_synthetic_tum>
        -DDATASET=${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_untrackable
        -DREFERENCE=${CMAKE_CURRENT_SOURCE_DIR}/golden/synthetic_tum
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_synthetic_tum_detects.cmake)
set_tests_properties(golden.dataset_detects_differences PROPERTIES
    FIXTURES_REQUIRED synthetic_tum_untrackable TIMEOUT ${shortTimeout} LABELS e2e)

# The benchmark script with the ground truth poses and with the ICP of the pipeline on a sequence that is
# long enough for the timing statistics, which skip the first 10 frames. The odd number of remaining
# frames lets the test recompute the median. The limits of the ATE are those of the end-to-end tests of
# the trackers.
add_test(NAME benchmark.generate_dataset COMMAND make_synthetic_tum ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_13 13)
set_tests_properties(benchmark.generate_dataset PROPERTIES
    FIXTURES_SETUP synthetic_tum_13 TIMEOUT ${longTimeout} LABELS e2e)
foreach(run synthetic_groundtruth:gt:1e-9 synthetic_opencl:opencl:1.2e-4)
    string(REPLACE ":" ";" run ${run})
    list(GET run 0 name)
    list(GET run 1 tracker)
    list(GET run 2 maxAte)
    add_test(NAME benchmark.${name}
        COMMAND ${CMAKE_COMMAND}
            -DBENCHMARK=${PROJECT_SOURCE_DIR}/tools/benchmark.sh
            -DBUILD_DIR=${PROJECT_BINARY_DIR}
            "-DBUILD_TYPE=${CMAKE_BUILD_TYPE}"
            -DDATASET=${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum_13
            -DTRACKER=${tracker}
            -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/benchmark_${name}
            -DFRAMES=13
            -DMAX_ATE=${maxAte}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_benchmark.cmake)
    set_tests_properties(benchmark.${name} PROPERTIES
        FIXTURES_REQUIRED synthetic_tum_13 TIMEOUT ${longTimeout} LABELS e2e)
endforeach()
