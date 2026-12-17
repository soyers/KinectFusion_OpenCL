# Runs the KinectFusion_OpenCL executable on a dataset and checks the reported model quality
# of the last frame, and the absolute trajectory error (ATE RMSE in m) and the relative pose error
# over one frame (RPE translation RMSE in m and rotation RMSE in degrees) of the estimated
# trajectory against the groundtruth.txt of the dataset.
#   cmake -DEXE=... -DEVALUATE=<kinfu_evaluate_trajectory> -DDATASET=... -DUSE_ICP=0|1
#         -DVOLUME_RES=... -DVOLUME_SIZE=... -DOUTPUT_DIR=... -DMIN_COVERAGE=... -DMAX_DEPTH_DIFF=...
#         -DMAX_ATE=... -DMAX_RPE_TRANSLATION=... -DMAX_RPE_ROTATION=... -P run_e2e.cmake
foreach(var EXE EVALUATE DATASET USE_ICP VOLUME_RES VOLUME_SIZE OUTPUT_DIR MIN_COVERAGE MAX_DEPTH_DIFF MAX_ATE
            MAX_RPE_TRANSLATION MAX_RPE_ROTATION)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE ${OUTPUT_DIR})
file(MAKE_DIRECTORY ${OUTPUT_DIR})
set(trajectory ${OUTPUT_DIR}/trajectory.txt)

# Run from an unrelated working directory to make sure the kernels are found anyway
execute_process(
    COMMAND ${EXE} --headless --input ${DATASET} --use-icp ${USE_ICP}
            --volume-res ${VOLUME_RES} --volume-size ${VOLUME_SIZE} --tsdf-max-trunc 0.05 --tsdf-min-trunc 0.05
            --slices-dir ${OUTPUT_DIR}/slices --trajectory ${trajectory}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE errors
)
message("${output}")
if(errors)
    message("stderr:\n${errors}")
endif()
if(NOT result EQUAL 0)
    message(FATAL_ERROR "KinectFusion_OpenCL failed with exit code ${result}")
endif()

string(REGEX MATCHALL "Model agreement: coverage=[0-9.]+ mean_abs_depth_diff=[0-9.]+" lines "${output}")
list(LENGTH lines count)
if(count EQUAL 0)
    message(FATAL_ERROR "No model agreement was reported")
endif()
list(GET lines -1 last)
string(REGEX REPLACE ".*coverage=([0-9.]+) .*" "\\1" coverage "${last}")
string(REGEX REPLACE ".*mean_abs_depth_diff=([0-9.]+)" "\\1" diff "${last}")
message(STATUS "last frame: coverage ${coverage}, mean absolute depth difference ${diff} m")

if(coverage LESS MIN_COVERAGE)
    message(FATAL_ERROR "Coverage ${coverage} is below ${MIN_COVERAGE}")
endif()
if(diff GREATER MAX_DEPTH_DIFF)
    message(FATAL_ERROR "Mean depth difference ${diff} m is above ${MAX_DEPTH_DIFF} m")
endif()

execute_process(
    COMMAND ${EVALUATE} ${DATASET}/groundtruth.txt ${trajectory}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE evaluation
    ERROR_VARIABLE errors
)
message("${evaluation}${errors}")
if(NOT result EQUAL 0)
    message(FATAL_ERROR "The evaluation of ${trajectory} failed")
endif()
string(REGEX MATCH "poses.estimated ([0-9]+)\nposes.associated ([0-9]+)" match "${evaluation}")
if(NOT CMAKE_MATCH_1 EQUAL count OR NOT CMAKE_MATCH_2 EQUAL count)
    message(FATAL_ERROR "Expected a pose with ground truth for each of the ${count} frames, "
                        "the trajectory has ${CMAKE_MATCH_1} poses of which ${CMAKE_MATCH_2} have ground truth")
endif()
# The ATE does not compare orientations, and its alignment hides errors that move all positions
# rigidly or, on the straight camera path of the synthetic sequences, mirror them. The RPE compares
# the estimated motion between consecutive frames, which depends on the orientations as well.
function(check_metric key limit)
    string(REGEX MATCH "${key} ([^\n]+)" match "${evaluation}")
    if(NOT CMAKE_MATCH_1 LESS_EQUAL limit)
        message(FATAL_ERROR "${key} ${CMAKE_MATCH_1} is above ${limit}")
    endif()
endfunction()
check_metric(ate.rmse_m ${MAX_ATE})
check_metric(rpe.1frame.translation.rmse_m ${MAX_RPE_TRANSLATION})
check_metric(rpe.1frame.rotation.rmse_deg ${MAX_RPE_ROTATION})

file(GLOB slices ${OUTPUT_DIR}/slices/TSDFValues_*.png)
list(LENGTH slices sliceCount)
if(NOT sliceCount EQUAL VOLUME_RES)
    message(FATAL_ERROR "Expected ${VOLUME_RES} TSDF slices, found ${sliceCount}")
endif()
