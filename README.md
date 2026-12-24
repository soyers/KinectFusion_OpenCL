KinectFusion OpenCL implementation
==============

[![CI](https://github.com/soyers/KinectFusion_OpenCL/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/soyers/KinectFusion_OpenCL/actions/workflows/ci.yml)

KinectFusion is an approach for reconstructing rigid geometric shapes using a consumer-grade RGB-D camera.
This repository is a development repository for creating an OpenCL implementation of the approach.
The library `kinfu` measures the surface in the depth images of a moving camera, fuses them into a volume and predicts the surface from it on an OpenCL device; the program `kinect_fusion` reconstructs the sequences of the TUM RGB-D benchmark with it.

# Installation
## Dependencies
- A C++20 compiler (GCC or Clang), CMake 3.25 or newer and Ninja
- OpenCL 1.2: the C headers, the [Khronos C++ bindings](https://github.com/KhronosGroup/OpenCL-CLHPP) (`CL/opencl.hpp`), the ICD loader and a driver (any GPU driver, or [PoCL](https://portablecl.org) for CPUs)
- Eigen 3.4
- For the program: [OpenCV](https://github.com/opencv/opencv) 4 (tested with 4.10, the version of Ubuntu 26.04) with the modules `core`, `imgcodecs` and, for its windows, `highgui`, and [CLI11](https://github.com/CLIUtils/CLI11) 2.x
- For the tests: GoogleTest and Python 3, and the OpenCV module `imgproc`; clang-format 21 for the format check

On Ubuntu 26.04 everything is installed by [ci/install-deps.sh](ci/install-deps.sh); its package `libopencv-dev` brings all modules of OpenCV, more than the program uses.
An OpenCV installation elsewhere is selected with `-DOpenCV_DIR=<directory of OpenCVConfig.cmake>`.

## Datasets
The project reads the associated rgb and depth files of a sequence in the format of the [RGB-D SLAM Dataset and Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).
The intrinsics of the depth camera default to those of the fr1 sequences; other cameras are given with `--fx`, `--fy`, `--cx` and `--cy`. All sequences of the benchmark store the depth with 5000 units per metre, the default of `--depth-scale`, which other datasets may need.
The script [downloadFreiburg.py](data/downloadFreiburg.py) downloads a sequence into the [data](data/) folder, writes the association file `rgbd_assoc_poses.txt` into its dataset folder and prints the command line that reconstructs it, with the calibrated intrinsics of the fr2 and fr3 cameras as options (TUM also suggests the ROS defaults for all cameras; the fr1 default and the baselines use the calibrated values).
The default volume, a 3 m cube, and the default depth truncation of 3 m suit the desk-sized fr1 scenes; scenes that reach farther, such as most fr2 sequences, need larger `--volume-size` and `--depth-truncation`. The camera of fr1/desk looks past the default volume for a while and is lost there until the program finds it again (see [Run](#run)); with `--volume-size 4` it is lost for a shorter time.
Without an argument it downloads [fr1/xyz](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz), other sequences are named as in the benchmark:

    python3 data/downloadFreiburg.py
    python3 data/downloadFreiburg.py fr1/desk    # into data/rgbd_dataset_freiburg1_desk
    python3 data/downloadFreiburg.py fr2/xyz     # into data/rgbd_dataset_freiburg2_xyz

## Build
The build configurations are CMake presets ([CMakePresets.json](CMakePresets.json)), each builds into `build/<preset>`:

    cmake --preset release
    cmake --build --preset release

| Preset          | Configuration                                                                          |
|-----------------|----------------------------------------------------------------------------------------|
| `release`       | Release build with the default compiler (GCC on Ubuntu)                                |
| `debug`         | Debug build                                                                            |
| `asan-ubsan`    | Debug build at `-O1` with AddressSanitizer and UndefinedBehaviorSanitizer              |
| `clang-release` | Release build with Clang                                                               |
| `library`       | Release build of the library and its tests only, without the program, OpenCV and CLI11 |
| `no-viewer`     | Release build of the program without its windows (`-DKINFU_WITH_VIEWER=OFF`)           |

All presets except `debug` are built in CI and treat compiler warnings as errors (`-DKINFU_WARNINGS_AS_ERRORS=OFF` turns this off).
`-DKINFU_BUILD_TESTS=OFF` leaves out the tests, `-DKINFU_BUILD_APP=OFF` the program and the tests that need it or OpenCV, like the `library` preset: the library and its other tests need neither OpenCV nor CLI11.
`-DKINFU_WITH_VIEWER=OFF` leaves out the windows of the program, like the `no-viewer` preset: OpenCV needs no `highgui` module then, and the program refuses to run without `--headless`.

## Run

    ./build/release/kinect_fusion [options]

The OpenCL kernels are compiled into the executable, so it does not need the source tree and can be started from any directory.
Without options, started from the repository root, it reconstructs the downloaded fr1/xyz sequence, tracking the camera with the ICP of the pipeline on the OpenCL device, and shows the measured and the predicted surface in windows unless `--headless` is given.
The ICP of the pipeline is meant for GPUs: on PoCL, an OpenCL device on the CPU, with 2 threads and under load from other work, it took 0.57 s to track a frame of fr1/xyz in the median (see [docs/benchmarks.md](docs/benchmarks.md#speed-of-the-two-icps)).
`--help` lists the options:

| Option | Default | Meaning |
|--------|---------|---------|
| `-i`, `--input <dir>` | `data/rgbd_dataset_freiburg1_xyz` | folder of the sequence |
| `-f`, `--filename <file>` | `rgbd_assoc_poses.txt` | association file, relative to the folder of the sequence or absolute |
| `--fx`, `--fy`, `--cx`, `--cy` | 517.3, 516.5, 318.6, 255.3 (the fr1 camera) | intrinsics of the depth camera in pixels, with the centre of the first pixel at 0 |
| `--depth-scale` | 5000 | units of the depth images per metre |
| `--tracker gt\|opencl` | `opencl` | where the camera poses come from: `opencl` tracks the camera with the ICP of the pipeline on the OpenCL device, `gt` uses the ground truth poses of the sequence |
| `--no-relocalization` | | do not search for the camera in the volume when its tracking has failed or got much worse (see below) |
| `--depth-min`, `--depth-truncation` | 0.01, 3 | measured depths outside of (depth-min, depth-truncation] in metres are invalid; independently of them, voxels less than 1 cm in front of the camera are not fused |
| `--volume-res` | 256 | voxels along each side of the volume, at most 1024 and as many as the device can allocate: the colors take 12 res^3 bytes in one buffer, which allows 563 with the 2 GiB of the integrated GPU of a Ryzen 5 7430U and 894 with PoCL on a machine with 32 GB (the program reports a larger resolution as an error) |
| `--volume-size` | 3 | side of the cubic volume in metres; the frame that places the volume (see below) puts its centre on the centroid of the measured points |
| `--tsdf-max-trunc`, `--tsdf-min-trunc` | 0.03, 0.03 | truncation of the signed distances behind and in front of the surface in metres |
| `--tsdf-max-weight` | 128 | largest accumulated weight of a voxel |
| `--headless` | | do not open any windows |
| `--max-frames <n>` | 0 (all) | stop after n frames |
| `--slices-dir <dir>` | `slices` | where the TSDF slices are written at the end, relative to the working directory; an empty string disables them |
| `--trajectory <file>` | | write the estimated camera pose of every frame in the volume (see below) in the [TUM format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) (`timestamp tx ty tz qx qy qz qw`) |
| `--opencl-device <name>` | | run on the OpenCL device whose name contains `<name>` |

Without `--opencl-device`, the device is chosen by the environment variable `KINFU_OPENCL_DEVICE` in the same way, otherwise the first GPU is used, otherwise the first OpenCL device.
A given name that no device name contains is an error, the program does not fall back to another device.

For every frame the program reports how well the raycasted model explains the measured depth (`Model agreement: coverage=... mean_abs_depth_diff=...`) and the time of the frame and of its stages.
Unless the poses are the ground truth (`--tracker gt`), it also reports the outcome of the tracking (`ICP: status=... iterations_l0=... inliers=... rmse=...`: the status, the iterations on each pyramid level and the statistics of the last iteration, see `IcpStatistics` in [icp.hpp](src/kinfu/include/kinfu/icp.hpp)).
When the tracking of a frame fails and the placement of the volume is confirmed (see below), the program searches the volume for the camera: from the places where it has been, and from the last one turned by up to 24 degrees. A pose is accepted only if the model explains the frame there and the frame determines it, because a frame fused at a wrong pose would damage the model for good. A frame whose camera is found is tracked from that pose and fused (`Frame: ... integrated (relocalized)`). The poses of the next frames are checked against the model as well until ten frames in a row have been fused. A view that can slide along the model, such as a plane or the edge between a wall and the floor, is not fused then either. While the model explains the frame at two different poses, the camera is not found at either of them.
Otherwise the frame is not fused into the model (`Model agreement: skipped (tracking failed)`) and keeps the pose of the previous frame, unless it discards the placement of the volume (see below), and the search continues with the next frame. The numbers of both kinds of frames are reported at the end.
A frame that is tracked, but with a far smaller share of inliers or a far larger residual than is usual in the sequence, is checked without a failure before it, too. If its colors contradict those of the model at the tracked pose, its tracking counts as failed. Otherwise the frame is fused, at a pose that the search finds if that explains clearly more of the frame and at the tracked one if not. The search is left out if the model agrees with the frame at the tracked pose, or if nearly nothing of the frame is behind the model there or nearly nothing in front of it, because then something can have been added to the scene or taken away. After a pose was replaced, the next nine frames are checked, too.
Where the model explains the depths of the frame, its colors are compared with those of the frame as well, so the search does not take a place for another one of the same shape in other colors. Where the frame or the model has no colors or little contrast in them, the shape decides alone, and the place can be mistaken, above all if only one of the two has been mapped.

The first frame with enough valid depths (1% of the pixels, and at least 64) places the volume.
With `--tracker opencl` that placement is provisional at first, because a frame that measures little of the scene can place the volume although no complete frame can be tracked in it: the tracking needs 10% of the valid points of a frame as inliers.
The first tracked frame whose inliers are at least 10% of all pixels, the most that any frame can need, confirms the placement for the rest of the sequence.
Until then, a frame whose tracking fails discards the placement (`Volume placement discarded: ...`) if it has enough valid depths to place the volume itself and no frame tracked before had at least 10% of its number of valid depths as inliers. The next frame with enough valid depths then places the volume again.
So a sequence recovers from a sparse start. The scan of a small object, which never confirms its placement and whose camera is not searched for, can survive the failure of a frame that measures about as much as the others, but the failure of one that measures much more, such as a complete frame, discards the scan with all its poses.
Where every frame has enough valid depths to place the volume but none can be tracked in the volume that the frame before it placed, placements and discards alternate to the end of the sequence.
The trajectory has no line for the frames before the volume is placed, nor for those of a discarded placement; where placements and discards alternate, it has at most the line of the last frame, if that frame placed the volume.

## Tests
    ctest --preset release

The suite contains host unit tests, tests of the OpenCL layer and of every component of the reconstruction with its kernels, tests of the pipeline on an analytic scene, end-to-end runs of the executable on a generated TUM style sequence, compared with [golden outputs](tests/golden/README.md), and tests of the benchmark and dataset scripts.
Their labels `host`, `opencl`, `e2e` and `scripts` select parts of the suite, e.g. `ctest --preset release -L opencl`.
The OpenCL tests run on any OpenCL device and select it by `KINFU_OPENCL_DEVICE` like the program.
Every test has a timeout of 60, 300 or 600 s, which `ctest --timeout` does not shorten; `-DKINFU_TEST_TIMEOUT=<s>` limits all of them, e.g. to 120 s on a GPU that is also the display. A timeout ends the test process, but a kernel that is running finishes nevertheless: the raycast limits the length of its dispatches instead (`Raycaster::kMaxSteps`).
To reproduce the CI environment (Ubuntu 26.04 with PoCL) locally, for example with the `asan-ubsan` preset:

    docker build -t kinfu-ci:26.04 --target base -f ci/Dockerfile ci
    docker run --rm --cpus=2 -v "$PWD":/src -w /src kinfu-ci:26.04 ci/build-and-test.sh asan-ubsan

The `gpu` target of [ci/Dockerfile](ci/Dockerfile) additionally contains the Mesa OpenCL driver for runs on a local GPU.

## Benchmarks
[tools/benchmark.sh](tools/benchmark.sh) runs the program on pinned frame sets of fr1/xyz and fr1/desk and evaluates the estimated trajectory against the ground truth (absolute trajectory error and relative pose error, computed by `kinfu_evaluate_trajectory`) together with the runtime of every stage.
[tools/compare_benchmark.sh](tools/compare_benchmark.sh) judges a run against the committed baselines by the acceptance rules.
The methodology, the parameters, the acceptance rules and how to reproduce a run are described in [docs/benchmarks.md](docs/benchmarks.md).

## Source layout
- [src/kinfu](src/kinfu): the reconstruction library `kinfu` on an OpenCL device. It depends on OpenCL (through the Khronos C++ bindings) and Eigen only, and builds with its tests without the program (`library` preset); its public headers are in [include/kinfu](src/kinfu/include/kinfu).
  - `kinfu::Pipeline` ([pipeline.hpp](src/kinfu/include/kinfu/pipeline.hpp)) measures the surface, tracks the camera against the model predicted from the last fused frame, fuses the frame at the estimated pose and predicts the model from that pose. After a tracking failure in a confirmed placement it searches for the camera in the volume (`Relocalizer`, [relocalizer.hpp](src/kinfu/relocalizer.hpp)); if it does not find it, the pose and model stay in place unless the failure discards a provisional placement. A pose given to `processFrame` skips what only the tracking needs and confirms the placement immediately. Otherwise confirmation requires inliers for at least `IcpSolverSettings::minInlierRatio` of all pixels in one tracked frame (`placement()`). Its input, a `DepthFrameView` of the raw images ([depth_frame.hpp](src/kinfu/include/kinfu/depth_frame.hpp)), and its parameters, the `Settings` ([settings.hpp](src/kinfu/include/kinfu/settings.hpp)), are plain types that do not need the OpenCL headers.
  - Its components own their kernels and device buffers: `InputFrame` (upload of the raw 16-bit depth and 8-bit color images, converted on the device), `Preprocessing` (bilateral filter and vertex and normal pyramids of the frames and of the model), `Icp` (point-to-plane ICP, coarse to fine over the pyramids: the device sums and solves the normal equations of every iteration, the host waits for it once per frame), `TsdfVolume` (TSDF integration) and `Raycaster` (model prediction).
  - The poses are kept in double precision on the host ([pose.hpp](src/kinfu/include/kinfu/pose.hpp)) and rounded to float only for the kernels.
  - The OpenCL layer in [src/kinfu/gpu](src/kinfu/gpu) selects the device (`gpu::Device`), builds the programs and reports OpenCL errors as exceptions that say what failed.
  - The kernels in [src/kinfu/kernels](src/kinfu/kernels) are compiled into the library by [cmake/EmbedKernels.cmake](cmake/EmbedKernels.cmake); every program is built as OpenCL C 1.2 with [common.cl](src/kinfu/kernels/common.cl) in front.
- [src/app](src/app): the program `kinect_fusion` with everything that needs OpenCV or CLI11: the options, reading TUM RGB-D sequences, the ground truth poses, the windows, the trajectory and the TSDF slices.
- [tools](tools): trajectory evaluation and benchmark scripts.
- [tests](tests): the test suite, see [Tests](#tests).
- [ci](ci): the dependencies, the CI image and the scripts of the [CI workflow](.github/workflows/ci.yml).

## Contributing
`main` is protected: changes are merged through pull requests only, and the `Build and test` check of the [CI workflow](.github/workflows/ci.yml) must pass before a pull request can be merged. It passes only if the jobs `gcc-release`, `clang-release`, `asan-ubsan` and `gcc-no-viewer` (one per CI preset) and `format` all succeed.

The C++ code and the OpenCL kernels follow [.clang-format](.clang-format) (clang-format 21, installed by [ci/install-deps.sh](ci/install-deps.sh)), with lines of at most 120 columns of ASCII text: format a file with `clang-format -i <file>`. [ci/check-format.sh](ci/check-format.sh) checks all sources, as the `format` job does. Other versions of clang-format format differently; where clang-format 21 is not the default, name it with `CLANG_FORMAT=clang-format-21 ci/check-format.sh`, or run the check in the image of the build container: `docker run --rm -v "$PWD":/src -w /src kinfu-ci:26.04 ci/check-format.sh`.

# References
- [KinectFusion Paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ismar2011.pdf)
- [OpenCV](https://opencv.org)
