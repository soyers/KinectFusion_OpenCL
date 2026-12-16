#!/bin/sh
# Builds OpenCV with the rgbd module from opencv_contrib and installs it into libs/opencv,
# where CMakeLists.txt picks it up automatically.
#
# Only needed if your system does not provide OpenCV with the contrib modules. On Ubuntu the
# packages from ci/install-deps.sh (libopencv-dev) are sufficient.
#
#   OPENCV_VERSION  release tag to build (default 4.10.0, the rgbd API of OpenCV 5 is not supported)
#   JOBS            parallel build jobs (default 2)
set -eu

OPENCV_VERSION="${OPENCV_VERSION:-4.10.0}"
JOBS="${JOBS:-2}"

# folder for externals
EXT="${PWD}/libs"
EXT_OPENCV="${EXT}/opencv"
EXT_SRCS="${EXT}/sources"
EXT_OPENCV_CONTRIB_MODULES="${EXT_SRCS}/opencv_contrib/modules"
echo "External folder: $EXT"
echo "External folder sources: $EXT_SRCS"
echo "External folder OpenCV: $EXT_OPENCV"
echo "External folder OpenCV_Contrib: $EXT_OPENCV_CONTRIB_MODULES"
echo "OpenCV version: $OPENCV_VERSION"
mkdir -p "$EXT_SRCS"
cd "$EXT_SRCS"

#Install OpenCV
[ -d opencv ] || git clone --depth 1 --branch "$OPENCV_VERSION" https://github.com/opencv/opencv.git
[ -d opencv_contrib ] || git clone --depth 1 --branch "$OPENCV_VERSION" https://github.com/opencv/opencv_contrib.git
cmake -S opencv -B opencv/build_opencv \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$EXT_OPENCV" \
    -DOPENCV_EXTRA_MODULES_PATH="$EXT_OPENCV_CONTRIB_MODULES" \
    -DBUILD_LIST=core,imgproc,imgcodecs,highgui,rgbd \
    -DWITH_CUDA=OFF \
    -DBUILD_TESTS=OFF \
    -DBUILD_PERF_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF
cmake --build opencv/build_opencv --parallel "$JOBS"
cmake --install opencv/build_opencv

cd "$EXT"
rm -rf "$EXT_SRCS"
