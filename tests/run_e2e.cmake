# Runs the KinectFusion_OpenCL executable on a dataset and checks the reported model quality
# of the last frame.
#   cmake -DEXE=... -DDATASET=... -DUSE_ICP=0|1 -DVOLUME_RES=... -DVOLUME_SIZE=... -DOUTPUT_DIR=... -DMIN_COVERAGE=... -DMAX_DEPTH_DIFF=... -P run_e2e.cmake
foreach(var EXE DATASET USE_ICP VOLUME_RES VOLUME_SIZE OUTPUT_DIR MIN_COVERAGE MAX_DEPTH_DIFF)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE ${OUTPUT_DIR})

# Run from an unrelated working directory to make sure the kernels are found anyway
execute_process(
    COMMAND ${EXE} --headless --input ${DATASET} --use-icp ${USE_ICP}
            --volume-res ${VOLUME_RES} --volume-size ${VOLUME_SIZE} --tsdf-max-trunc 0.05 --tsdf-min-trunc 0.05
            --slices-dir ${OUTPUT_DIR}/slices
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

file(GLOB slices ${OUTPUT_DIR}/slices/TSDFValues_*.png)
list(LENGTH slices sliceCount)
if(NOT sliceCount EQUAL VOLUME_RES)
    message(FATAL_ERROR "Expected ${VOLUME_RES} TSDF slices, found ${sliceCount}")
endif()
