# Checks that check_synthetic_tum fails for a changed sequence and reports exactly what changed.
# The sequence with an untrackable frame differs from the reference sequence only in frame 3: in
# its pose (line 5 of both text files), its depth image and its color image.
#   cmake -DCHECK=<check_synthetic_tum> -DDATASET=<sequence with untrackable frame 3> -DREFERENCE=<reference dir>
#         -P check_synthetic_tum_detects.cmake
foreach(var CHECK DATASET REFERENCE)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

execute_process(COMMAND ${CHECK} ${DATASET} ${REFERENCE} RESULT_VARIABLE result OUTPUT_VARIABLE report ERROR_VARIABLE errors)
message("${report}${errors}")
string(REGEX MATCHALL "[^\n]+ (EXCEEDED|DIFFERS)" lines "${report}")
set(changed "")
foreach(line IN LISTS lines)
    string(REGEX REPLACE "^([^:]+):.*" "\\1" file "${line}")
    list(APPEND changed "${file}")
endforeach()
list(REMOVE_DUPLICATES changed)
set(expected groundtruth.txt rgbd_assoc_poses.txt depth/3.png rgb/3.png)
if(NOT result EQUAL 1 OR NOT "${changed}" STREQUAL "${expected}")
    message(FATAL_ERROR "check_synthetic_tum exited with ${result} and reported [${changed}] as changed, expected 1 and [${expected}]")
endif()
foreach(file groundtruth.txt rgbd_assoc_poses.txt)
    if(NOT report MATCHES "${file}: largest difference of a pose value [^\n]+ in line 5 ")
        message(FATAL_ERROR "The difference in ${file} was not found in line 5, the pose of frame 3")
    endif()
endforeach()
