# Build:  cmake --preset release && cmake --build --preset release
# Test:   ctest --preset release
# CMakePresets.json defines the other configurations (debug, asan-ubsan, clang-release, library).
# A custom OpenCV installation can be selected with -DOpenCV_DIR=<path to OpenCVConfig.cmake>
cmake_minimum_required(VERSION 3.25)

#############################################################################
##################### Set up project and cmake options ######################
#############################################################################
project(KinectFusion_OpenCL LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KINFU_BUILD_APP "Build the program kinect_fusion, which needs OpenCV and CLI11" ON)
option(KINFU_BUILD_TESTS "Build the test suite (without the program: the tests of the library)" ON)
option(KINFU_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
# For runs on a GPU that is also the display, e.g. 120: a test that hangs the GPU should not do so for
# the 300 or 600 s of the longer tests
set(KINFU_TEST_TIMEOUT "" CACHE STRING "Upper limit of the timeout of every test in seconds, empty for none")
if(NOT KINFU_TEST_TIMEOUT STREQUAL "" AND NOT KINFU_TEST_TIMEOUT MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "KINFU_TEST_TIMEOUT must be a positive number of seconds, not \"${KINFU_TEST_TIMEOUT}\"")
endif()


#############################################################################
############################# Include libraries #############################
#############################################################################
# Every library is linked as an imported target: a library whose package was not searched fails the
# configuration instead of being linked by its name, which would succeed where it happens to be
# installed
set(CMAKE_LINK_LIBRARIES_ONLY_TARGETS ON)

# The library needs Eigen and OpenCL
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

# OpenCL: the ICD loader (module shipped with CMake) and the Khronos C++ bindings
find_package(OpenCL REQUIRED)
find_package(OpenCLHeaders REQUIRED)
find_package(OpenCLHeadersCpp REQUIRED)

# The program and its tests also need CLI11 and OpenCV
if(KINFU_BUILD_APP)
    # CLI11, the command line parser of the executable
    find_package(CLI11 2 REQUIRED CONFIG)

    # OpenCV 3.1 or newer with the rgbd module from opencv_contrib. A local installation created by
    # setup_external.sh in libs/opencv is used if it exists, -DOpenCV_DIR still takes precedence.
    if(EXISTS ${PROJECT_SOURCE_DIR}/libs/opencv)
        list(APPEND CMAKE_PREFIX_PATH ${PROJECT_SOURCE_DIR}/libs/opencv)
    endif()
    find_package(OpenCV REQUIRED COMPONENTS opencv_core opencv_imgproc opencv_imgcodecs opencv_highgui opencv_rgbd)
    if(OpenCV_VERSION VERSION_LESS 3.1)
        message(FATAL_ERROR "OpenCV 3.1 or newer is required, found ${OpenCV_VERSION}")
    endif()
endif()

include(cmake/EmbedKernels.cmake)


#############################################################################
########################### set compiler options ############################
#############################################################################
# Warnings for every target of the project, including the tests
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_COMPILE_WARNING_AS_ERROR ${KINFU_WARNINGS_AS_ERRORS})


#############################################################################
################################## Targets ##################################
#############################################################################
add_subdirectory(src/kinfu)
if(KINFU_BUILD_APP)
    add_subdirectory(src/app)
endif()
add_subdirectory(tools)


#############################################################################
################################### Tests ###################################
#############################################################################
if(KINFU_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
