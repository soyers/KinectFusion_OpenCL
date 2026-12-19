# Build:  cmake --preset release && cmake --build --preset release
# Test:   ctest --preset release
# CMakePresets.json defines the other configurations (debug, asan-ubsan, clang-release, library,
# no-viewer).
# A custom OpenCV installation can be selected with -DOpenCV_DIR=<path to OpenCVConfig.cmake>
cmake_minimum_required(VERSION 3.25)

#############################################################################
##################### Set up project and cmake options ######################
#############################################################################
project(KinectFusion_OpenCL LANGUAGES CXX)

include(CMakeDependentOption)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KINFU_BUILD_APP "Build the program kinect_fusion, which needs OpenCV and CLI11" ON)
cmake_dependent_option(KINFU_WITH_VIEWER
    "Build the windows of kinect_fusion, which need the highgui module of OpenCV; without them it runs with --headless"
    ON "KINFU_BUILD_APP" OFF)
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

    # OpenCV 4, only the modules that the program uses: the matrices, the image files and the windows
    # of the viewer. The tests also detect colour edges (imgproc, in test_pipeline.cpp).
    set(kinfuOpenCvComponents opencv_core opencv_imgcodecs)
    if(KINFU_WITH_VIEWER)
        list(APPEND kinfuOpenCvComponents opencv_highgui)
    endif()
    if(KINFU_BUILD_TESTS)
        list(APPEND kinfuOpenCvComponents opencv_imgproc)
    endif()
    find_package(OpenCV 4 REQUIRED COMPONENTS ${kinfuOpenCvComponents})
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
