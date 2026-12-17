# Build:  cmake --preset release && cmake --build --preset release
# Test:   ctest --preset release
# CMakePresets.json defines the other configurations (debug, asan-ubsan, clang-release).
# A custom OpenCV installation can be selected with -DOpenCV_DIR=<path to OpenCVConfig.cmake>
cmake_minimum_required(VERSION 3.25)

if(POLICY CMP0167)
    # Use the BoostConfig.cmake shipped with Boost instead of the removed FindBoost module
    cmake_policy(SET CMP0167 NEW)
endif()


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

option(KINFU_BUILD_TESTS "Build the test suite" ON)
option(KINFU_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)


#############################################################################
############################# Include libraries #############################
#############################################################################
# Eigen
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

# Boost
find_package(Boost REQUIRED COMPONENTS program_options)

# OpenCV 3.1 or newer with the rgbd module from opencv_contrib. A local installation created by
# setup_external.sh in libs/opencv is used if it exists, -DOpenCV_DIR still takes precedence.
if(EXISTS ${PROJECT_SOURCE_DIR}/libs/opencv)
    list(APPEND CMAKE_PREFIX_PATH ${PROJECT_SOURCE_DIR}/libs/opencv)
endif()
find_package(OpenCV REQUIRED COMPONENTS opencv_core opencv_imgproc opencv_imgcodecs opencv_highgui opencv_rgbd)
if(OpenCV_VERSION VERSION_LESS 3.1)
    message(FATAL_ERROR "OpenCV 3.1 or newer is required, found ${OpenCV_VERSION}")
endif()

# OpenCL (module shipped with CMake)
find_package(OpenCL REQUIRED)


#############################################################################
########################### set compiler options ############################
#############################################################################
# Warnings for every target of the project, including the tests
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_COMPILE_WARNING_AS_ERROR ${KINFU_WARNINGS_AS_ERRORS})

add_library(kinfu_core STATIC
    src/OpenclFrame.cpp
    src/kernelExecutors.cpp
    src/tsdf.cpp
    src/raycaster.cpp
    src/icp.cpp
    src/rgbdBenchTUM.cpp
    src/paramProvider.cpp
)
target_include_directories(kinfu_core PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(kinfu_core PUBLIC
    ${OpenCV_LIBS}
    OpenCL::OpenCL
    Boost::program_options
    Eigen3::Eigen
)
target_compile_definitions(kinfu_core PUBLIC
    # Pass project directory to C++ program (default dataset and output locations)
    PROJECT_DIR="${PROJECT_SOURCE_DIR}"
    # Absolute kernel location, so the program can be started from any directory
    KINFU_KERNEL_DIR="${PROJECT_SOURCE_DIR}/src"
    # The host code uses the OpenCL 1.2 API
    CL_TARGET_OPENCL_VERSION=120
)

add_executable(${PROJECT_NAME} src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE kinfu_core)

add_subdirectory(tools)


#############################################################################
################################### Tests ###################################
#############################################################################
if(KINFU_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
