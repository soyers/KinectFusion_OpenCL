find_package(GTest REQUIRED)
include(GoogleTest)

# Host only unit tests
add_executable(kinfu_host_tests test_host.cpp)
target_link_libraries(kinfu_host_tests PRIVATE kinfu_core GTest::gtest_main)
gtest_discover_tests(kinfu_host_tests DISCOVERY_MODE PRE_TEST PROPERTIES TIMEOUT 60 LABELS host)

add_executable(kinfu_trajectory_tests test_trajectory.cpp)
target_link_libraries(kinfu_trajectory_tests PRIVATE kinfu_trajectory_evaluation GTest::gtest_main)
gtest_discover_tests(kinfu_trajectory_tests DISCOVERY_MODE PRE_TEST PROPERTIES TIMEOUT 60 LABELS host)

# Kernel and pipeline tests, they need an OpenCL device (PoCL in CI)
add_executable(kinfu_kernel_tests test_kernels.cpp)
target_link_libraries(kinfu_kernel_tests PRIVATE kinfu_core GTest::gtest_main)
gtest_discover_tests(kinfu_kernel_tests DISCOVERY_MODE PRE_TEST PROPERTIES TIMEOUT 300 LABELS opencl)

add_executable(kinfu_pipeline_tests test_pipeline.cpp)
target_link_libraries(kinfu_pipeline_tests PRIVATE kinfu_core GTest::gtest_main)
gtest_discover_tests(kinfu_pipeline_tests DISCOVERY_MODE PRE_TEST PROPERTIES TIMEOUT 300 LABELS opencl)

# End to end tests of the executable on a synthetic TUM sequence
add_executable(make_synthetic_tum make_synthetic_tum.cpp)
target_link_libraries(make_synthetic_tum PRIVATE kinfu_core)

set(E2E_DATASET ${CMAKE_CURRENT_BINARY_DIR}/synthetic_tum)
add_test(NAME e2e.generate_dataset COMMAND make_synthetic_tum ${E2E_DATASET} 6)
set_tests_properties(e2e.generate_dataset PROPERTIES FIXTURES_SETUP synthetic_tum LABELS e2e)

add_test(NAME e2e.help COMMAND KinectFusion_OpenCL --help)
set_tests_properties(e2e.help PROPERTIES PASS_REGULAR_EXPRESSION "--use-icp" LABELS e2e)

add_test(NAME e2e.missing_dataset_fails COMMAND KinectFusion_OpenCL --headless --input ${CMAKE_CURRENT_BINARY_DIR}/does_not_exist)
set_tests_properties(e2e.missing_dataset_fails PROPERTIES WILL_FAIL TRUE LABELS e2e)

# Limits with a margin over the values measured with PoCL. In ground truth mode the poses are only
# rounded to float (ATE 6e-8 m, RPE 1.1e-7 m and 1.8e-6 degrees). The ICP tracks the noise-free
# sequence with an ATE of 7.4e-5 m and an RPE of 8.8e-5 m and 0.063 degrees.
foreach(mode groundtruth icp)
    if(mode STREQUAL "icp")
        set(use_icp 1)
        set(max_ate 5e-4)
        set(max_rpe_translation 5e-4)
        set(max_rpe_rotation 0.3)
    else()
        set(use_icp 0)
        set(max_ate 1e-6)
        set(max_rpe_translation 1e-6)
        set(max_rpe_rotation 1e-4)
    endif()
    add_test(NAME e2e.${mode}
        COMMAND ${CMAKE_COMMAND}
            -DEXE=$<TARGET_FILE:KinectFusion_OpenCL>
            -DEVALUATE=$<TARGET_FILE:kinfu_evaluate_trajectory>
            -DDATASET=${E2E_DATASET}
            -DUSE_ICP=${use_icp}
            -DVOLUME_RES=192
            -DVOLUME_SIZE=3
            -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/e2e_${mode}
            -DMIN_COVERAGE=0.99
            -DMAX_DEPTH_DIFF=0.005
            -DMAX_ATE=${max_ate}
            -DMAX_RPE_TRANSLATION=${max_rpe_translation}
            -DMAX_RPE_ROTATION=${max_rpe_rotation}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_e2e.cmake)
    set_tests_properties(e2e.${mode} PROPERTIES FIXTURES_REQUIRED synthetic_tum TIMEOUT 600 LABELS e2e)
endforeach()

# Dataset download and association scripts
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME scripts.dataset COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/test_dataset_scripts.py)
    set_tests_properties(scripts.dataset PROPERTIES TIMEOUT 60 LABELS scripts)
endif()
