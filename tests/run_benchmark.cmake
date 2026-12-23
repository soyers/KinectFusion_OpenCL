# Runs tools/benchmark.sh with a tracker on a generated sequence and checks its outputs, and that it
# refuses to record a baseline with an unknown revision or one marked dirty, a partial frame set or
# a build type other than Release, a tracker that does not exist, and options without a value.
#   cmake -DBENCHMARK=<benchmark.sh> -DBUILD_DIR=... -DBUILD_TYPE=<build type of BUILD_DIR> -DDATASET=...
#         -DTRACKER=gt|opencl -DOUTPUT_DIR=... -DFRAMES=... -DMAX_ATE=... -P run_benchmark.cmake

# A script does not inherit the policies of the project. Without them CMake 3 drops the empty elements of
# a list (CMP0007), here the columns without a value in frames.csv, and the ones after them move up.
cmake_minimum_required(VERSION 3.25)

foreach(var BENCHMARK BUILD_DIR BUILD_TYPE DATASET TRACKER OUTPUT_DIR FRAMES MAX_ATE)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE ${OUTPUT_DIR})

# The frame set is given relative to the working directory
execute_process(
    COMMAND sh ${BENCHMARK} --build-dir ${BUILD_DIR} --revision test-revision --tracker ${TRACKER}
            ${DATASET} rgbd_assoc_poses.txt ${OUTPUT_DIR}
    WORKING_DIRECTORY ${DATASET}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE errors)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "The benchmark failed (${result}):\n${output}\n${errors}")
endif()
message(STATUS "${output}")

file(STRINGS ${OUTPUT_DIR}/summary.txt summary)
function(summary_value key variable)
    list(FILTER summary INCLUDE REGEX "^${key} ")
    list(LENGTH summary count)
    if(NOT count EQUAL 1)
        message(FATAL_ERROR "summary.txt has ${count} lines for ${key}")
    endif()
    string(REGEX REPLACE "^${key} " "" value "${summary}")
    set(${variable} "${value}" PARENT_SCOPE)
endfunction()

function(expect key expected)
    summary_value(${key} value)
    if(NOT value STREQUAL expected)
        message(FATAL_ERROR "${key} is '${value}', expected '${expected}'")
    endif()
endfunction()
expect(revision test-revision)
expect(baseline no)
expect(build.type "${BUILD_TYPE}")
expect(tracker ${TRACKER})
expect(relocalization no)
# The key of the baselines (see docs/benchmarks.md): 1 for the ICP of the pipeline, 0 for the ground truth
if(TRACKER STREQUAL "opencl")
    expect(parameters.use_icp 1)
else()
    expect(parameters.use_icp 0)
endif()
expect(frames.processed ${FRAMES})
expect(frames.tracking_failures 0)
expect(frames.relocalized 0)
expect(poses.associated ${FRAMES})
# Frames excluded from the timing statistics by benchmark.sh
set(warmupFrames 10)
math(EXPR timedFrames "${FRAMES} - ${warmupFrames}")
expect(timing.frames ${timedFrames})

# The CPU limits of the run
summary_value(host.cpus cpus)
if(NOT cpus MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "host.cpus is '${cpus}'")
endif()
set(cpuMax "")
if(EXISTS /sys/fs/cgroup/cpu.max)
    file(STRINGS /sys/fs/cgroup/cpu.max cpuMax)
endif()
expect(host.cpu_max "${cpuMax}")
expect(env.POCL_CPU_MAX_CU_NUM "$ENV{POCL_CPU_MAX_CU_NUM}")
# The load averages of /proc/loadavg over 1, 5 and 15 minutes
foreach(key host.loadavg_start host.loadavg_end)
    summary_value(${key} load)
    if(EXISTS /proc/loadavg AND NOT load MATCHES "^[0-9.]+ [0-9.]+ [0-9.]+$")
        message(FATAL_ERROR "${key} is '${load}'")
    endif()
endforeach()

summary_value(opencl.device device)
if(device STREQUAL "")
    message(FATAL_ERROR "The OpenCL device is missing in the summary")
endif()
summary_value(ate.rmse_m ate)
if(NOT ate LESS_EQUAL MAX_ATE)
    message(FATAL_ERROR "ATE RMSE ${ate} m exceeds ${MAX_ATE} m")
endif()

# Header and one complete line per frame
file(STRINGS ${OUTPUT_DIR}/frames.csv frames)
list(LENGTH frames lineCount)
math(EXPR expectedLines "${FRAMES} + 1")
if(NOT lineCount EQUAL expectedLines)
    message(FATAL_ERROR "frames.csv has ${lineCount} lines, expected ${expectedLines}")
endif()
# The pipeline tracks every frame but the first, which places the volume, unless the poses are given,
# as the ground truth poses are: then it tracks none. The columns: frame, tracked, coverage,
# mean_abs_depth_diff_m, the times of the frame, the ICP, the integration, the raycast, the
# preprocessing, the model pyramid and the tracking, then the outcome of the ICP of the pipeline.
# A frame that it did not track has no time of the ICP, the model pyramid and the tracking and no outcome.
set(number "[0-9.e+-]+")
set(time "[0-9.]+")
set(fused "1,${number},${number}")
set(noTracking ",,,,,,,,,")
set(untrackedFrame "${fused},${time},,${time},${time},${time},,,${noTracking}$")
if(TRACKER STREQUAL "opencl")
    set(firstFramePattern "^0,${untrackedFrame}")
    set(framePattern "^[0-9]+,${fused},${time},${time},${time},${time},${time},${time},${time},")
    string(APPEND framePattern "Ok,[0-9]+,[0-9]+,[0-9]+,[0-9]+,[0-9]+,${number},${number},[0-6],[01]$")
else()
    set(firstFramePattern "^0,${untrackedFrame}")
    set(framePattern "^[0-9]+,${untrackedFrame}")
endif()
list(GET frames 1 firstFrame)
if(NOT firstFrame MATCHES "${firstFramePattern}")
    message(FATAL_ERROR "Unexpected first line of frames.csv: ${firstFrame}")
endif()
list(SUBLIST frames 2 -1 laterFrames)
foreach(row IN LISTS laterFrames)
    if(NOT row MATCHES "${framePattern}")
        message(FATAL_ERROR "Unexpected line of frames.csv: ${row}")
    endif()
endforeach()
# The tracking time is the sum of the preprocessing, the ICP and the model pyramid, printed with 6
# significant digits like each part, so it differs from the sum of the printed parts by at most half a
# unit of its last digit, less than 1e-5 of it. The ICP of the pipeline counts its inliers among the
# valid points of the frame. CMake has no floating-point arithmetic: awk checks the lines, in the C
# locale like benchmark.sh. The ground truth rows have no tracking, which their pattern checks.
execute_process(
    COMMAND ${CMAKE_COMMAND} -E env LC_ALL=C awk -F, -v tracker=${TRACKER} [=[
        NR > 2 && tracker == "opencl" {
            sum = $9 + $6 + $10
            if ($11 - sum > 1e-5 * $11 || sum - $11 > 1e-5 * $11)
                print "Unexpected tracking time in the line of frames.csv: " $0
            if (!($16 > 0 && $17 >= $16))
                print "Unexpected inliers or valid points in the line of frames.csv: " $0
        }
    ]=] ${OUTPUT_DIR}/frames.csv
    RESULT_VARIABLE result
    OUTPUT_VARIABLE problems)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "awk failed: ${result}")
elseif(NOT problems STREQUAL "")
    message(FATAL_ERROR "${problems}")
endif()

# The timing statistics, recomputed from frames.csv. For an odd number of timed frames the median
# and the p95 (nearest rank) are the times of single frames, which the summary contains unchanged.
# A stage without a time in any timed frame, the ICP, the model pyramid and the tracking of the ground
# truth poses, has the statistic nan.
math(EXPR odd "${timedFrames} % 2")
if(NOT odd)
    message(FATAL_ERROR "The number of timed frames must be odd, ${timedFrames} is not")
endif()
math(EXPR medianRank "(${timedFrames} + 1) / 2")
math(EXPR p95Rank "(95 * ${timedFrames} + 99) / 100")
# Checks that a timing statistic is the time of the given rank (counted from 1, ascending) of times
function(expect_rank key times rank)
    summary_value(${key} value)
    list(FIND times "${value}" index)
    set(below 0)
    set(notAbove 0)
    foreach(time IN LISTS times)
        if(time LESS value)
            math(EXPR below "${below} + 1")
        endif()
        if(time LESS_EQUAL value)
            math(EXPR notAbove "${notAbove} + 1")
        endif()
    endforeach()
    if(index EQUAL -1 OR below GREATER_EQUAL rank OR notAbove LESS rank)
        message(FATAL_ERROR "${key} is '${value}', expected the time of rank ${rank} of [${times}]")
    endif()
endfunction()
list(SUBLIST frames 1 -1 rows)
foreach(stage frame:4 icp:5 tsdf_integration:6 raycast:7 preprocessing:8 model_pyramid:9 tracking:10)
    string(REGEX MATCH "^[^:]+" name ${stage})
    string(REGEX MATCH "[0-9]+$" column ${stage})
    set(times "")
    foreach(row IN LISTS rows)
        string(REPLACE "," ";" fields "${row}")
        list(GET fields 0 frame)
        if(frame GREATER_EQUAL warmupFrames)
            list(GET fields ${column} time)
            list(APPEND times ${time})
        endif()
    endforeach()
    if(times STREQUAL "")
        expect(timing.${name}.median_ms nan)
        expect(timing.${name}.p95_ms nan)
    else()
        expect_rank(timing.${name}.median_ms "${times}" ${medianRank})
        expect_rank(timing.${name}.p95_ms "${times}" ${p95Rank})
    endif()
endforeach()

# Baselines need the revision of a clean source tree, the whole frame set and a Release build. They
# are refused before anything runs.
#   expect_refused(<build dir> <reason in the message> <options>...)
function(expect_refused buildDir reason)
    execute_process(
        COMMAND sh ${BENCHMARK} --build-dir ${buildDir} --baseline ${ARGN}
                ${DATASET} ${DATASET}/rgbd_assoc_poses.txt ${OUTPUT_DIR}/baseline
        RESULT_VARIABLE result
        OUTPUT_QUIET
        ERROR_VARIABLE errors)
    if(result EQUAL 0 OR NOT errors MATCHES "Refusing to record a baseline with ${reason}" OR EXISTS ${OUTPUT_DIR}/baseline)
        message(FATAL_ERROR "A baseline with the options ${ARGN} was not refused because of ${reason} (${result}): ${errors}")
    endif()
endfunction()
expect_refused(${BUILD_DIR} "the revision 'unknown'" --revision unknown)
expect_refused(${BUILD_DIR} "the revision 'abc1234-dirty'" --revision abc1234-dirty)
expect_refused(${BUILD_DIR} "--max-frames" --revision abc1234 --max-frames 3)
file(WRITE ${OUTPUT_DIR}/debug_build/CMakeCache.txt "CMAKE_BUILD_TYPE:STRING=Debug\n")
expect_refused(${OUTPUT_DIR}/debug_build "the build type 'Debug'" --revision abc1234)

# The ICP of OpenCV, the tracker cpu of earlier revisions, does not exist any more
execute_process(
    COMMAND sh ${BENCHMARK} --build-dir ${BUILD_DIR} --tracker cpu
            ${DATASET} ${DATASET}/rgbd_assoc_poses.txt ${OUTPUT_DIR}/cpu
    RESULT_VARIABLE result
    OUTPUT_QUIET
    ERROR_VARIABLE errors)
if(NOT result EQUAL 2 OR NOT errors MATCHES "--tracker must be gt or opencl" OR EXISTS ${OUTPUT_DIR}/cpu)
    message(FATAL_ERROR "--tracker cpu was not refused (${result}): ${errors}")
endif()

# An empty value is refused like a missing one, rather than taken for the default tracker
execute_process(
    COMMAND sh ${BENCHMARK} --build-dir ${BUILD_DIR} --tracker ""
            ${DATASET} ${DATASET}/rgbd_assoc_poses.txt ${OUTPUT_DIR}/empty
    RESULT_VARIABLE result
    OUTPUT_QUIET
    ERROR_VARIABLE errors)
if(NOT result EQUAL 2 OR NOT errors MATCHES "--tracker needs a value" OR EXISTS ${OUTPUT_DIR}/empty)
    message(FATAL_ERROR "An empty --tracker was not refused (${result}): ${errors}")
endif()
