# Tests of the OpenCL tracking core and of the sensor noise model of the synthetic scene, with the
# stricter warnings of the library: implicit narrowing and shadowed names are errors here as well.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wshadow -Wconversion)
endif()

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
