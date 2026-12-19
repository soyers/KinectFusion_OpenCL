# Runs a copy of the executable that lies in a directory of its own, from another working
# directory, on the first frames of a dataset, and checks that it processes them and writes the
# TSDF slices into the working directory. The OpenCL programs are compiled into the executable, so
# it needs no files of the source or the build tree.
#   cmake -DEXE=... -DDATASET=... -DOUTPUT_DIR=... -P run_relocated.cmake
foreach(var EXE DATASET OUTPUT_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE ${OUTPUT_DIR})
file(MAKE_DIRECTORY ${OUTPUT_DIR}/bin ${OUTPUT_DIR}/work)
file(COPY ${EXE} DESTINATION ${OUTPUT_DIR}/bin)
cmake_path(GET EXE FILENAME name)

# With the ground truth poses, so that frame 1 is fused whatever a tracker makes of the coarse volume
set(volumeRes 32)
execute_process(
    COMMAND ${OUTPUT_DIR}/bin/${name} --headless --input ${DATASET} --tracker gt --max-frames 2
            --volume-res ${volumeRes}
    WORKING_DIRECTORY ${OUTPUT_DIR}/work
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE errors
)
message("${output}")
if(errors)
    message("stderr:\n${errors}")
endif()
if(NOT result EQUAL 0)
    message(FATAL_ERROR "The copy of the executable failed with exit code ${result}")
endif()
if(NOT output MATCHES "Frame: 1 integrated")
    message(FATAL_ERROR "The copy of the executable did not integrate frame 1")
endif()

# The default directory of the slices is relative to the working directory
file(GLOB slices ${OUTPUT_DIR}/work/slices/TSDFValues_*.png)
list(LENGTH slices sliceCount)
if(NOT sliceCount EQUAL volumeRes)
    message(FATAL_ERROR "Expected ${volumeRes} TSDF slices in the working directory, found ${sliceCount}")
endif()
