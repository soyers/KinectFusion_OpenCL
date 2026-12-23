# Runs kinect_fusion on a dataset and checks
# - that tracking fails exactly for the frames in TRACKING_FAILURES (default: none), and that
#   these frames are not fused, with no times of the fusion, and keep the pose of the previous frame
#   if the placement stays,
# - that exactly the frames that the pipeline tracked have the times of the tracking,
# - that exactly the frames in RELOCALIZED_FRAMES (default: none) were tracked only after the camera was
#   found in the volume,
# - that the placement of the volume is discarded exactly after the frames in DISCARDED_PLACEMENTS
#   (default: none),
# - that the trajectory has the poses of the frames from FIRST_POSE (default: 0) on, the frames in
#   the volume that stays placed (see Pipeline::processFrame),
# - the reported model quality of the last frame,
# - the absolute trajectory error (ATE RMSE in m) and the relative pose error over one frame (RPE
#   translation RMSE in m and rotation RMSE in degrees) of the tracked frames against the
#   groundtruth.txt of the dataset,
# - if GOLDEN_DIR is given, that the trajectory and the model agreement of every frame match the
#   golden outputs within their tolerances (see golden/README.md).
#   cmake -DEXE=... -DEVALUATE=<kinfu_evaluate_trajectory> -DDATASET=... -DTRACKER=gt|opencl
#         -DVOLUME_RES=... -DVOLUME_SIZE=... -DOUTPUT_DIR=... -DMIN_COVERAGE=... -DMAX_DEPTH_DIFF=...
#         -DMAX_ATE=... -DMAX_RPE_TRANSLATION=... -DMAX_RPE_ROTATION=... [-DTRACKING_FAILURES=<frame>;...]
#         [-DRELOCALIZED_FRAMES=<frame>;...] [-DDISCARDED_PLACEMENTS=<frame>;...] [-DFIRST_POSE=<frame>]
#         [-DOPTIONS=<further options of kinect_fusion>;...] [-DCOMPARE_GOLDEN=<compare_golden> -DGOLDEN_DIR=...]
#         -P run_e2e.cmake
foreach(var EXE EVALUATE DATASET TRACKER VOLUME_RES VOLUME_SIZE OUTPUT_DIR MIN_COVERAGE MAX_DEPTH_DIFF MAX_ATE
            MAX_RPE_TRANSLATION MAX_RPE_ROTATION)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()
if(NOT DEFINED FIRST_POSE OR FIRST_POSE STREQUAL "")
    set(FIRST_POSE 0)
endif()

file(REMOVE_RECURSE ${OUTPUT_DIR})
file(MAKE_DIRECTORY ${OUTPUT_DIR})
set(trajectory ${OUTPUT_DIR}/trajectory.txt)

# Run from an unrelated working directory to make sure the kernels are found anyway
execute_process(
    COMMAND ${EXE} --headless --input ${DATASET} --tracker ${TRACKER}
            --volume-res ${VOLUME_RES} --volume-size ${VOLUME_SIZE} --tsdf-max-trunc 0.05 --tsdf-min-trunc 0.05
            --slices-dir ${OUTPUT_DIR}/slices --trajectory ${trajectory} ${OPTIONS}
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
    message(FATAL_ERROR "kinect_fusion failed with exit code ${result}")
endif()

# One model agreement line per frame
string(REGEX MATCHALL "Model agreement: [^\n]+" agreement "${output}")
list(LENGTH agreement count)
if(count EQUAL 0)
    message(FATAL_ERROR "No model agreement was reported")
endif()
list(JOIN agreement "\n" agreementLines)
file(WRITE ${OUTPUT_DIR}/model_agreement.txt "${agreementLines}\n")

string(REGEX MATCHALL "Frame: [0-9]+ not integrated \\(tracking failed\\)" failureLines "${output}")
set(failures "")
foreach(line IN LISTS failureLines)
    string(REGEX REPLACE "Frame: ([0-9]+) .*" "\\1" frame "${line}")
    list(APPEND failures ${frame})
endforeach()
if(NOT "${failures}" STREQUAL "${TRACKING_FAILURES}")
    message(FATAL_ERROR "Tracking failed for the frames [${failures}], expected [${TRACKING_FAILURES}]")
endif()
list(LENGTH failures failureCount)
if(NOT output MATCHES "Tracking failures: ${failureCount} of ${count} frames")
    message(FATAL_ERROR "The number of tracking failures was not reported correctly")
endif()

string(REGEX MATCHALL "Frame: [0-9]+ integrated \\(relocalized\\)\n" relocalizedLines "${output}")
set(relocalized "")
foreach(line IN LISTS relocalizedLines)
    string(REGEX REPLACE "Frame: ([0-9]+) .*" "\\1" frame "${line}")
    list(APPEND relocalized ${frame})
endforeach()
if(NOT "${relocalized}" STREQUAL "${RELOCALIZED_FRAMES}")
    message(FATAL_ERROR "The frames [${relocalized}] were relocalized, expected [${RELOCALIZED_FRAMES}]")
endif()
list(LENGTH relocalized relocalizedCount)
if(NOT output MATCHES "Relocalized frames: ${relocalizedCount}\n")
    message(FATAL_ERROR "The number of relocalized frames was not reported correctly")
endif()

# The frames after which the placement of the volume was discarded, reported right after their
# "Frame:" line
string(REGEX MATCHALL "Frame: [0-9]+ [^\n]*\nVolume placement discarded" discardLines "${output}")
set(discards "")
foreach(line IN LISTS discardLines)
    string(REGEX REPLACE "Frame: ([0-9]+) .*" "\\1" frame "${line}")
    list(APPEND discards ${frame})
endforeach()
string(REGEX MATCHALL "Volume placement discarded" allDiscards "${output}")
list(LENGTH discards discardCount)
list(LENGTH allDiscards allDiscardCount)
if(NOT "${discards}" STREQUAL "${DISCARDED_PLACEMENTS}" OR NOT discardCount EQUAL allDiscardCount)
    message(FATAL_ERROR "The placement of the volume was discarded after the frames [${discards}] "
                        "(${allDiscardCount} reports), expected [${DISCARDED_PLACEMENTS}]")
endif()

# A pose for each frame from FIRST_POSE on, in the order of the frames: the timestamps are those of
# the ground truth, which has a line for every frame
file(STRINGS ${trajectory} poses REGEX "^[^#]")
list(LENGTH poses poseCount)
math(EXPR expectedPoseCount "${count} - ${FIRST_POSE}")
if(NOT poseCount EQUAL expectedPoseCount)
    message(FATAL_ERROR "Expected a pose for each of the ${expectedPoseCount} frames from frame ${FIRST_POSE} on, "
                        "the trajectory has ${poseCount}")
endif()
file(STRINGS ${DATASET}/groundtruth.txt truth REGEX "^[^#]")
set(frame ${FIRST_POSE})
foreach(pose IN LISTS poses)
    list(GET truth ${frame} truthPose)
    string(REGEX MATCH "^[^ ]+" timestamp "${pose}")
    string(REGEX MATCH "^[^ ]+" truthTimestamp "${truthPose}")
    if(NOT timestamp STREQUAL truthTimestamp)
        message(FATAL_ERROR "The pose of frame ${frame} has the timestamp ${timestamp}, expected ${truthTimestamp}")
    endif()
    math(EXPR frame "${frame} + 1")
endforeach()

set(failuresWithAPose "")
foreach(frame IN LISTS failures)
    list(GET agreement ${frame} line)
    if(NOT line STREQUAL "Model agreement: skipped (tracking failed)")
        message(FATAL_ERROR "Frame ${frame} was not tracked, but its model agreement is reported: ${line}")
    endif()
    # Only failures in the surviving placement have a held pose in the trajectory.
    if(NOT frame LESS FIRST_POSE)
        if(frame EQUAL FIRST_POSE)
            message(FATAL_ERROR "Frame ${frame} was not tracked, but it has the first pose of the trajectory")
        endif()
        math(EXPR poseIndex "${frame} - ${FIRST_POSE}")
        math(EXPR previous "${poseIndex} - 1")
        list(GET poses ${previous} previousPose)
        list(GET poses ${poseIndex} heldPose)
        string(REGEX REPLACE "^[^ ]+ " "" previousPose "${previousPose}")
        string(REGEX REPLACE "^[^ ]+ " "" heldPose "${heldPose}")
        if(NOT heldPose STREQUAL previousPose)
            message(FATAL_ERROR "Frame ${frame} was not tracked, but its pose differs from the one of the previous frame")
        endif()
        list(APPEND failuresWithAPose ${poseIndex})
        # The volume was placed before the frame, so the frame was tracked and has the outcome of the ICP
        if(NOT output MATCHES "Frame: ${frame} not integrated[^\n]*\n(Volume placement discarded[^\n]*\n)?ICP: status=")
            message(FATAL_ERROR "The outcome of the ICP of frame ${frame} is not reported")
        endif()
    endif()
    # The lines of the frame follow its "Frame:" line up to the model agreement of the next frame
    set(otherLines "(Volume placement discarded[^\n]*\n|(ICP|Frame time|Preprocessing time|Model pyramid time|Relocalization time)[^\n]*\n)*")
    if(output MATCHES "Frame: ${frame} not integrated[^\n]*\n${otherLines}(TSDF integration|Raycast) time")
        message(FATAL_ERROR "Frame ${frame} was not fused, but times of its fusion are reported")
    endif()
endforeach()

# A frame that the pipeline tracked, fused or not, has the outcome of the ICP and the times of the ICP
# and of the pyramid of the model that it was tracked against. Without a line of the ICP, a frame was
# not tracked and has neither time.
set(trackedFrame "ICP: status=[^\n]*\nFrame time: [^\n]*\nPreprocessing time: [^\n]*\nModel pyramid time: [^\n]*\nICP time: ")
string(REGEX MATCHALL "${trackedFrame}" trackedFrames "${output}")
list(LENGTH trackedFrames trackedFrameCount)
foreach(line "ICP: status=" "Model pyramid time: " "ICP time: ")
    string(REGEX MATCHALL "${line}" lines "${output}")
    list(LENGTH lines lineCount)
    if(NOT lineCount EQUAL trackedFrameCount)
        message(FATAL_ERROR "The output has ${lineCount} lines '${line}...', but ${trackedFrameCount} frames with every "
                            "line of the tracking")
    endif()
endforeach()

list(GET agreement -1 last)
if(NOT last MATCHES "^Model agreement: coverage=([0-9.e+-]+) mean_abs_depth_diff=([0-9.e+-]+)$")
    message(FATAL_ERROR "No model agreement was reported for the last frame: ${last}")
endif()
set(coverage ${CMAKE_MATCH_1})
set(diff ${CMAKE_MATCH_2})
message(STATUS "last frame: coverage ${coverage}, mean absolute depth difference ${diff} m")

if(coverage LESS MIN_COVERAGE)
    message(FATAL_ERROR "Coverage ${coverage} is below ${MIN_COVERAGE}")
endif()
if(diff GREATER MAX_DEPTH_DIFF)
    message(FATAL_ERROR "Mean depth difference ${diff} m is above ${MAX_DEPTH_DIFF} m")
endif()

# The held poses of the frames whose tracking failed are known to be wrong, the ATE is
# evaluated for the tracked frames only
set(trackedPoses ${poses})
if(failuresWithAPose)
    list(REMOVE_AT trackedPoses ${failuresWithAPose})
endif()
list(JOIN trackedPoses "\n" content)
set(trackedTrajectory ${OUTPUT_DIR}/tracked_trajectory.txt)
file(WRITE ${trackedTrajectory} "${content}\n")

execute_process(
    COMMAND ${EVALUATE} ${DATASET}/groundtruth.txt ${trackedTrajectory}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE evaluation
    ERROR_VARIABLE errors
)
message("${evaluation}${errors}")
if(NOT result EQUAL 0)
    message(FATAL_ERROR "The evaluation of ${trackedTrajectory} failed")
endif()
list(LENGTH failuresWithAPose heldCount)
math(EXPR expectedCount "${poseCount} - ${heldCount}")
string(REGEX MATCH "poses.estimated ([0-9]+)\nposes.associated ([0-9]+)" match "${evaluation}")
if(NOT CMAKE_MATCH_1 EQUAL expectedCount OR NOT CMAKE_MATCH_2 EQUAL expectedCount)
    message(FATAL_ERROR "Expected a pose with ground truth for each of the ${expectedCount} tracked frames, "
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

if(DEFINED GOLDEN_DIR)
    execute_process(COMMAND ${COMPARE_GOLDEN} ${GOLDEN_DIR} ${OUTPUT_DIR} RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "The outputs in ${OUTPUT_DIR} differ from the golden outputs in ${GOLDEN_DIR}")
    endif()
endif()
