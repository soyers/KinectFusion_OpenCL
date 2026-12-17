# Checks that compare_golden fails for differences beyond the tolerances, in the trajectory and in
# the model agreement on their own. The golden outputs of the ground truth run are compared with
# outputs made of the trajectory of one golden run and the model agreement of another. The ICP run
# differs from the ground truth run by 2.4e-4 m and 0.14 degrees in the poses, by 4.2e-5 in the
# coverage and by 5.9e-5 m in the mean absolute depth difference. The tolerances are set here, below
# these differences, so that the test does not depend on the tolerances of the golden outputs.
#   cmake -DCOMPARE_GOLDEN=<compare_golden> -DGOLDEN_DIR=<golden> -DOUTPUT_DIR=... -P check_compare_golden.cmake
foreach(var COMPARE_GOLDEN GOLDEN_DIR OUTPUT_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE ${OUTPUT_DIR})
set(golden ${OUTPUT_DIR}/golden)
file(COPY ${GOLDEN_DIR}/groundtruth/trajectory.txt ${GOLDEN_DIR}/groundtruth/model_agreement.txt DESTINATION ${golden})
file(WRITE ${golden}/tolerances.txt "position_m 1e-5\nrotation_deg 0.005\ncoverage 1e-5\ndepth_difference_m 2e-5\n")

# Compares outputs made of the trajectory of <trajectory run> and the model agreement of
# <agreement run> with the golden outputs. compare_golden must exit with 1 and report exactly the
# quantities given after the runs as exceeding their tolerances.
function(expect_exceeded trajectoryRun agreementRun)
    set(output ${OUTPUT_DIR}/${trajectoryRun}_trajectory_${agreementRun}_agreement)
    file(COPY ${GOLDEN_DIR}/${trajectoryRun}/trajectory.txt ${GOLDEN_DIR}/${agreementRun}/model_agreement.txt
         DESTINATION ${output})
    execute_process(COMMAND ${COMPARE_GOLDEN} ${golden} ${output} RESULT_VARIABLE result OUTPUT_VARIABLE report)
    message("${report}")
    string(REGEX MATCHALL "largest [^\n]+ EXCEEDED" lines "${report}")
    set(exceeded "")
    foreach(line IN LISTS lines)
        string(REGEX REPLACE "^largest (.+) difference .*" "\\1" quantity "${line}")
        list(APPEND exceeded "${quantity}")
    endforeach()
    if(NOT result EQUAL 1 OR NOT "${exceeded}" STREQUAL "${ARGN}")
        message(FATAL_ERROR "compare_golden exited with ${result} and reported [${exceeded}] as exceeded, "
                            "expected 1 and [${ARGN}]")
    endif()
endfunction()

expect_exceeded(icp groundtruth "position (m)" "rotation (deg)")
expect_exceeded(groundtruth icp "coverage" "mean absolute depth difference (m)")
