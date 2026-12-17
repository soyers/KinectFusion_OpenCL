KinectFusion OpenCL implementation
==============

[![CI](https://github.com/soyers/KinectFusion_OpenCL/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/soyers/KinectFusion_OpenCL/actions/workflows/ci.yml)

KinectFusion is an approach for reconstructing rigid geometric shapes using a consumer-grade RGB-D camera.
This repository is a development repository for creating an OpenCL implementation of the approach.

# Installation
## Dependencies
- A C++20 compiler (GCC or Clang), CMake 3.25 or newer and Ninja
- OpenCL 1.2 headers, ICD loader and a driver (any GPU driver, or [PoCL](https://portablecl.org) for CPUs)
- [OpenCV](https://github.com/opencv/opencv) 3.1 or newer (4.x recommended) with the `rgbd` module from [OpenCV Contrib](https://github.com/opencv/opencv_contrib)
- [CLI11](https://github.com/CLIUtils/CLI11) 2.x
- Eigen 3.4
- GoogleTest for the test suite

On Ubuntu 26.04 everything is installed by [ci/install-deps.sh](ci/install-deps.sh).
If your system does not provide OpenCV with the contrib modules, [setup_external.sh](setup_external.sh) builds a pinned OpenCV release into `libs/opencv`, which is then found automatically.

## Datasets
The project reads the associated rgb and depth files of a sequence in the format of the [RGB-D SLAM Dataset and Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).
The intrinsics of the depth camera default to those of the fr1 sequences; other cameras are given with `--fx`, `--fy`, `--cx` and `--cy`. All sequences of the benchmark store the depth with 5000 units per metre, the default of `--depth-scale`, which other datasets may need.
The script [downloadFreiburg.py](data/downloadFreiburg.py) downloads a sequence into the [data](data/) folder, writes the association file `rgbd_assoc_poses.txt` into its dataset folder and prints the command line that reconstructs it, with the calibrated intrinsics of the fr2 and fr3 cameras as options (TUM also suggests the ROS defaults for all cameras; the fr1 default and the baselines use the calibrated values).
The default volume, a 3 m cube, and the default depth truncation of 3 m suit the desk-sized fr1 scenes; scenes that reach farther, such as most fr2 sequences, need larger `--volume-size` and `--depth-truncation`.
Without an argument it downloads [fr1/xyz](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz), other sequences are named as in the benchmark:

    python3 data/downloadFreiburg.py
    python3 data/downloadFreiburg.py fr1/desk    # into data/rgbd_dataset_freiburg1_desk
    python3 data/downloadFreiburg.py fr2/xyz     # into data/rgbd_dataset_freiburg2_xyz

## Build and run
The build configurations are CMake presets ([CMakePresets.json](CMakePresets.json)), each builds into `build/<preset>`:

    cmake --preset release
    cmake --build --preset release
    ./build/release/kinect_fusion

| Preset          | Configuration                                                        |
|-----------------|----------------------------------------------------------------------|
| `release`       | Release build with the default compiler (GCC on Ubuntu)              |
| `debug`         | Debug build                                                          |
| `asan-ubsan`    | Debug build with AddressSanitizer and UndefinedBehaviorSanitizer     |
| `clang-release` | Release build with Clang                                             |

All presets except `debug` are built in CI and treat compiler warnings as errors (`-DKINFU_WARNINGS_AS_ERRORS=OFF` turns this off).

The OpenCL kernels are compiled into the executable, so it does not need the source tree and can be started from any directory.
Without arguments, started from the repository root, the reconstruction runs on the downloaded fr1/xyz sequence. `--help` lists all options, for example:

- `--input <dir>` and `--filename <file>`: dataset folder and association file (relative to the dataset folder or absolute)
- `--tracker gt`: use the ground truth poses of the dataset instead of tracking the camera with the ICP of OpenCV (`--tracker cpu`, the default); `--use-icp 0|1` is the older name of `--tracker gt|cpu`
- `--fx`, `--fy`, `--cx`, `--cy`: the intrinsics of the depth camera in pixels, with the centre of the first pixel at 0 (default: the fr1 camera); `--depth-scale`: depth image units per metre (default: 5000)
- `--depth-min`, `--depth-truncation`: measured depths outside (depth-min, depth-truncation] in metres are invalid (default: (0.01, 3])
- `--headless`: do not open any windows, `--max-frames <n>`: stop after n frames
- `--slices-dir <dir>`: where the TSDF slices are written at the end (default: `slices` in the working directory, an empty string disables them)
- `--trajectory <file>`: write the estimated camera pose of every frame in the [TUM format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) (`timestamp tx ty tz qx qy qz qw`)
- `--opencl-device <name>`: run on the OpenCL device whose name contains `<name>`

Without `--opencl-device`, the device is chosen by the environment variable `KINFU_OPENCL_DEVICE` in the same way, otherwise the first GPU is used, otherwise the first OpenCL device.
A given name that no device name contains is an error, the program does not fall back to another device.
The OpenCL tests select their device by `KINFU_OPENCL_DEVICE` as well.

For every frame the program reports how well the raycasted model explains the measured depth (`Model agreement: coverage=... mean_abs_depth_diff=...`).
A frame whose tracking fails keeps the pose of the previous frame and is not fused into the model (`Model agreement: skipped (tracking failed)`); the number of such frames is reported at the end.

## Tests
    ctest --preset release

The suite contains host unit tests, tests of the OpenCL layer and of every component of the reconstruction with its kernels, a fusion and ICP test on an analytic scene, end-to-end runs of the executable on a generated TUM style sequence, compared with [golden outputs](tests/golden/README.md), and tests of the dataset scripts.
The OpenCL tests run on any OpenCL device. To reproduce the CI environment (Ubuntu 26.04 with PoCL) locally, for example with the `asan-ubsan` preset:

    docker build -t kinfu-ci:26.04 --target base -f ci/Dockerfile ci
    docker run --rm --cpus=2 -v "$PWD":/src -w /src kinfu-ci:26.04 ci/build-and-test.sh asan-ubsan

The `gpu` target of [ci/Dockerfile](ci/Dockerfile) additionally contains the Mesa OpenCL driver for runs on a local GPU.

## Benchmarks
[tools/benchmark.sh](tools/benchmark.sh) runs the program on pinned frame sets of fr1/xyz and fr1/desk and evaluates the estimated trajectory against the ground truth (absolute trajectory error and relative pose error, computed by `kinfu_evaluate_trajectory`) together with the runtime of every stage.
[tools/compare_benchmark.sh](tools/compare_benchmark.sh) judges a run against the committed baselines by the acceptance rules.
The methodology, the parameters, the acceptance rules and how to reproduce a run are described in [docs/benchmarks.md](docs/benchmarks.md).

## Source layout
- [src/kinfu](src/kinfu): the reconstruction library `kinfu` on an OpenCL device. It depends on OpenCL (through the Khronos C++ bindings) and Eigen only. `kinfu::Pipeline` runs the reconstruction: for each frame it measures the surface, fuses the frame into the volume at the pose of its camera and predicts the model from that pose. Its components `InputFrame` (upload of the raw 16-bit depth and 8-bit color images, converted on the device), `SurfaceMeasurement` (vertex and normal maps), `TsdfVolume` (TSDF integration) and `Raycaster` own their kernels and device buffers. The poses are kept in double precision on the host and rounded to float only for the kernels. The OpenCL layer in [src/kinfu/gpu](src/kinfu/gpu) selects the device, builds the programs and reports OpenCL errors as exceptions that say what failed. The kernels in [src/kinfu/kernels](src/kinfu/kernels) are compiled into the library, every program is built with [common.cl](src/kinfu/kernels/common.cl) in front.
- [src/app](src/app): the executable with everything that needs OpenCV: reading TUM RGB-D sequences, the tracking of the camera (the ground truth or the ICP of OpenCV, which gives the pipeline the pose of each frame), the windows and the TSDF slices.
- [tools](tools): trajectory evaluation and benchmark scripts, [tests](tests): the test suite.

## Contributing
`main` is protected: changes are merged through pull requests only, and the `Build and test` check of the [CI workflow](.github/workflows/ci.yml) must pass before a pull request can be merged. It passes only if the jobs `gcc-release`, `clang-release` and `asan-ubsan` (one per CI preset) and `format` all succeed.

The C++ code and the OpenCL kernels follow [.clang-format](.clang-format) (clang-format 21, installed by [ci/install-deps.sh](ci/install-deps.sh)), with lines of at most 120 columns of ASCII text: format a file with `clang-format -i <file>`. [ci/check-format.sh](ci/check-format.sh) checks all sources, as the `format` job does. Other versions of clang-format format differently; where clang-format 21 is not the default, name it with `CLANG_FORMAT=clang-format-21 ci/check-format.sh`, or run the check in the image of the build container: `docker run --rm -v "$PWD":/src -w /src kinfu-ci:26.04 ci/check-format.sh`.

# References
- [KinectFusion Paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ismar2011.pdf)
- [OpenCV](https://opencv.org)
