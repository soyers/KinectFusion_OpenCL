# Checks that compare_golden fails for a difference beyond a tolerance in every quantity, on its own and
# together with the others, and accepts a difference of half the tolerance. The golden outputs and the
# outputs under test are written here, three frames each, so that the test does not depend on any golden
# run of the end-to-end tests or on their tolerances: the tolerances below are those of tolerances.txt
# written here.
#   cmake -DCOMPARE_GOLDEN=<compare_golden> -DOUTPUT_DIR=... -P check_compare_golden.cmake
foreach(var COMPARE_GOLDEN OUTPUT_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE ${OUTPUT_DIR})

# Writes the outputs of a run. The second frame differs from the golden one by its x position, its
# rotation about the z axis (the quaternion qz, qw) and its model agreement. The last frame is the
# golden one again: the largest difference counts, not that of the last frame.
function(write_run directory x qz qw coverage depth)
    file(WRITE ${directory}/trajectory.txt
"# estimated camera poses T_volume_camera
# timestamp tx ty tz qx qy qz qw
1000.0000000 0.5 -0.25 1.5 0 0 0 1
1000.0333333 ${x} -0.2375 1.4875 0 0 ${qz} ${qw}
1000.0666667 0.525 -0.225 1.475 0 0 0 1
")
    file(WRITE ${directory}/model_agreement.txt
"Model agreement: coverage=0.99 mean_abs_depth_diff=0.0025
Model agreement: coverage=${coverage} mean_abs_depth_diff=${depth}
Model agreement: coverage=0.97 mean_abs_depth_diff=0.0035
")
endfunction()

set(golden ${OUTPUT_DIR}/golden)
write_run(${golden} 0.5125 0 1 0.98 0.003)
file(WRITE ${golden}/tolerances.txt "position_m 1e-5\nrotation_deg 0.005\ncoverage 1e-5\ndepth_difference_m 2e-5\n")

# Compares the outputs written by write_run with the golden outputs. compare_golden must exit with 1 and
# report exactly the quantities given after the values as exceeding their tolerances, or exit with 0 and
# report none if there are none.
function(check_comparison name x qz qw coverage depth)
    set(output ${OUTPUT_DIR}/${name})
    write_run(${output} ${x} ${qz} ${qw} ${coverage} ${depth})
    execute_process(COMMAND ${COMPARE_GOLDEN} ${golden} ${output} RESULT_VARIABLE result OUTPUT_VARIABLE report)
    message("${name}:\n${report}")
    string(REGEX MATCHALL "largest [^\n]+ EXCEEDED" lines "${report}")
    set(exceeded "")
    foreach(line IN LISTS lines)
        string(REGEX REPLACE "^largest (.+) difference .*" "\\1" quantity "${line}")
        list(APPEND exceeded "${quantity}")
    endforeach()
    set(expectedResult 0)
    if(NOT "${ARGN}" STREQUAL "")
        set(expectedResult 1)
    endif()
    if(NOT result EQUAL expectedResult OR NOT "${exceeded}" STREQUAL "${ARGN}")
        message(FATAL_ERROR "${name}: compare_golden exited with ${result} and reported [${exceeded}] as exceeded, "
                            "expected ${expectedResult} and [${ARGN}]")
    endif()
endfunction()

# The outputs of the golden run are accepted
check_comparison(identical 0.5125 0 1 0.98 0.003)

# Twice the tolerance: 2e-5 m, 0.01 degrees about z, 2e-5 and 4e-5 m
check_comparison(position 0.51252 0 1 0.98 0.003 "position (m)")
check_comparison(rotation 0.5125 8.7266462489e-05 0.99999999619228 0.98 0.003 "rotation (deg)")
check_comparison(coverage 0.5125 0 1 0.98002 0.003 "coverage")
check_comparison(depth 0.5125 0 1 0.98 0.00304 "mean absolute depth difference (m)")

# All four at once: every one of them is reported, not only the first
check_comparison(all 0.51252 8.7266462489e-05 0.99999999619228 0.98002 0.00304
                 "position (m)" "rotation (deg)" "coverage" "mean absolute depth difference (m)")

# Half the tolerance: 5e-6 m, 0.0025 degrees about z, 5e-6 and 1e-5 m
check_comparison(position_within 0.512505 0 1 0.98 0.003)
check_comparison(rotation_within 0.5125 2.1816615648e-05 0.99999999976202 0.98 0.003)
check_comparison(coverage_within 0.5125 0 1 0.980005 0.003)
check_comparison(depth_within 0.5125 0 1 0.98 0.00301)
