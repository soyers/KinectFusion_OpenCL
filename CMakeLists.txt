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

include(cmake/EmbedKernels.cmake)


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
# The host code uses the OpenCL 1.2 API
target_compile_definitions(kinfu_core PUBLIC CL_TARGET_OPENCL_VERSION=120)
# The sources of the OpenCL programs are compiled into the library, so the executable needs no
# files of the source tree at run time
kinfu_embed_kernels(kinfu_core NAMESPACE kinfu::kernels BASE_DIR src SOURCES
    src/clMath.hpp
    src/helpers.hpp
    src/cl/normalMap.cl
    src/cl/raycastVolume.cl
    src/cl/tsdfIntegration.cl
    src/cl/vertexMap.cl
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
