# Tests of the OpenCL tracking core and of the sensor noise model of the synthetic scene, with the
# stricter warnings of the library: implicit narrowing and shadowed names are errors here as well.
# The older tests of the library in tests/ were not written for these warnings and build without them.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wshadow -Wconversion)
endif()

# Scenes with exact correspondences, the CPU references of the kernels (reference, and icp_solver with
# se3 for the solver of the ICP) and the OpenCL environment
add_library(kinfu_tracking_test_support STATIC
    icp_solver.cpp
    point_scenes.cpp
    reference.cpp
    se3.cpp
    tracking_environment.cpp
)
target_include_directories(kinfu_tracking_test_support PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/tests         # normal_sampler.hpp, test_common.hpp
    $<TARGET_PROPERTY:kinfu,SOURCE_DIR> # the private headers of the library: kernels/icp_layout.h, icp_program.hpp
)
target_link_libraries(kinfu_tracking_test_support PUBLIC kinfu GTest::gtest)

# Pure host code: pyramid intrinsics, the reference solver and its pose update, status rules, choice of
# the ICP work-group size on fake devices
add_executable(kinfu_tracking_host_tests
    test_icp_checks.cpp
    test_icp_solver.cpp
    test_icp_work_group_size.cpp
    test_intrinsics.cpp
    test_se3.cpp
)
target_link_libraries(kinfu_tracking_host_tests PRIVATE kinfu_tracking_test_support GTest::gtest_main)
gtest_discover_tests(kinfu_tracking_host_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${shortTimeout} LABELS host)

# The kernels of the ICP on the OpenCL device of the other kernel tests
add_executable(kinfu_tracking_tests test_icp_reduction.cpp test_icp_solve.cpp)
target_link_libraries(kinfu_tracking_tests PRIVATE kinfu_tracking_test_support GTest::gtest_main)
gtest_discover_tests(kinfu_tracking_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${mediumTimeout} LABELS opencl)

# The tests below need the synthetic scene, which is rendered into OpenCV images. OpenCV is searched
# only for the program.
if(NOT KINFU_BUILD_APP)
    return()
endif()

# The sensor noise model of the synthetic scene, pure host code
add_executable(kinfu_sensor_noise_tests test_sensor_noise.cpp)
target_include_directories(kinfu_sensor_noise_tests PRIVATE ${PROJECT_SOURCE_DIR}/tests) # synthetic_scene.hpp
target_link_libraries(kinfu_sensor_noise_tests PRIVATE Eigen3::Eigen opencv_core GTest::gtest_main)
gtest_discover_tests(kinfu_sensor_noise_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${shortTimeout} LABELS host)

# Inputs rendered from the synthetic scene
add_library(kinfu_tracking_scene_support STATIC rendered_scenes.cpp)
target_link_libraries(kinfu_tracking_scene_support PUBLIC kinfu_tracking_test_support opencv_core)

# Preprocessing and the whole ICP on rendered frames, on the OpenCL device of the other kernel tests.
# The rendering on the host makes them 20 to 35 times slower with the sanitizers (-O0), like the other
# tests that render the synthetic scene.
add_executable(kinfu_tracking_scene_tests test_icp.cpp test_preprocessing.cpp)
target_link_libraries(kinfu_tracking_scene_tests PRIVATE kinfu_tracking_scene_support GTest::gtest_main)
gtest_discover_tests(kinfu_tracking_scene_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT ${discoveryTimeout}
                     PROPERTIES TIMEOUT ${longTimeout} LABELS opencl)

# Timing of preprocessing and ICP at 640x480, on the synthetic scene and noise model of the tests
# (see tracking_benchmark.cpp); the test only runs it once.
add_executable(kinfu_tracking_benchmark tracking_benchmark.cpp)
target_link_libraries(kinfu_tracking_benchmark PRIVATE kinfu_tracking_scene_support)
add_test(NAME benchmark.tracking COMMAND kinfu_tracking_benchmark 1 0)
set_tests_properties(benchmark.tracking PROPERTIES TIMEOUT ${mediumTimeout} LABELS opencl)
