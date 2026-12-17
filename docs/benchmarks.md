# Benchmarks

The benchmarks measure the tracking accuracy and the runtime of KinectFusion_OpenCL on fixed
frame sets of the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), so
that revisions can be compared with each other.
[tools/benchmark.sh](../tools/benchmark.sh) runs the executable and evaluates the run.

## Frame sets

A frame set is an association file in the format read by the executable (`--filename`). The
frame sets are committed and used unchanged by every benchmark, `summary.txt` records their
POSIX `cksum`:

| Sequence | Frame set | Frames | `frame_set.cksum` |
|----------|-----------|--------|-------------------|
| fr1/xyz | [associations/fr1_xyz.txt](benchmarks/associations/fr1_xyz.txt) | 757 of 798 | 3615481979 |
| fr1/desk | [associations/fr1_desk.txt](benchmarks/associations/fr1_desk.txt) | 551 of 595 | 1302833970 |

They were written by [downloadFreiburg.py](../data/downloadFreiburg.py): every frame pairs a
depth image with a ground truth pose and a color image, each within 0.02 s. Depth images
without such partners are dropped, which is why the frame sets do not contain all depth images
of the sequences.

## Parameters

`tools/benchmark.sh` passes all reconstruction parameters explicitly, so that a change of the
defaults of the executable does not change the benchmark:

| Parameter | Value |
|-----------|-------|
| `--volume-res` | 256 voxels per side |
| `--volume-size` | 3 m |
| `--depth-truncation` | 3 m |
| `--normal-deriv-trunc` | 0.3 m |
| `--tsdf-max-trunc`, `--tsdf-min-trunc` | 0.03 m |
| `--tsdf-max-weight` | 128 |

The camera is tracked with ICP (`--use-icp 1`, the default) or follows the ground truth poses
(`--use-icp 0`). The ground truth mode measures the reconstruction and its runtime without
tracking errors.

## Outputs

The output directory of a run contains:

| File | Content |
|------|---------|
| `log.txt` | the complete output of the executable |
| `trajectory.txt` | the estimated pose `T_volume_camera` of every frame in the TUM format; a frame whose tracking failed keeps the pose of the previous frame |
| `frames.csv` | per frame: tracking success, model agreement (coverage and mean absolute depth difference) and the stage timings in ms |
| `summary.txt` | `key value` lines: revision, build type, CPU limits, OpenCL platform and device, parameters, number of frames and of tracking failures, the trajectory metrics and the timing statistics |

## Metrics

[kinfu_evaluate_trajectory](../tools/evaluate_trajectory.cpp) evaluates the trajectory against
the `groundtruth.txt` of the sequence, with the metrics of Sturm et al., "A Benchmark for the
Evaluation of RGB-D SLAM Systems" (IROS 2012). The definitions are documented in
[trajectory_evaluation.hpp](../tools/trajectory_evaluation.hpp).

* Estimated and ground truth poses are associated by timestamp: unique pairs, the smallest
  difference first, at most 0.02 s apart.
* ATE (`ate.*_m`): the estimated positions are aligned to the ground truth with the best rigid
  transformation (no scale); statistics of the remaining position errors in m.
* RPE (`rpe.1frame.*`, `rpe.1s.*`): the error of the estimated motion between two frames, one
  frame and one second apart; statistics of the translation errors in m and of the rotation
  errors in degrees. It needs no alignment.
* Every metric is reported as `rmse`, `mean`, `median`, `p99` and `max`.
* The summary evaluates the trajectory as it is written: a frame whose tracking failed enters
  the ATE and the RPE with the held pose of the previous frame.
* Model agreement (`coverage`, `mean_abs_depth_diff_m` in `frames.csv`): the fraction of the
  valid measured depths of a frame for which the model has a depth, and the mean absolute
  difference of these depths. The model is raycast from the estimated pose of the frame after
  the frame has been fused, so the model agreement shows how consistent the model is with the
  frame it has just fused, not how accurate the pose or the model is: a frame fused at a
  wrong pose agrees with the model it has changed. A frame whose tracking failed is not fused
  and has no model agreement. The executable prints it with 8 significant digits.
* Timings (`timing.<stage>.median_ms`, `timing.<stage>.p95_ms`): wall clock time per frame,
  measured after all OpenCL work of the stage has finished. `frame` covers the whole frame
  from reading the images to the model agreement, `tsdf_integration` and `raycast` the kernels.
  `icp` is not only the ICP: it also includes the download of the depth map from the OpenCL
  device, its conversion into an OpenCV matrix (`interleave`) and the conversion of the color
  image to gray (`cv::cvtColor`). The first 10 frames are excluded, they include the program
  setup; the p95 uses the nearest rank method.

## Acceptance rule

A change that must not change the tracking behaviour, or not make it worse, is compared with a
baseline on the same frame set. The common acceptance rule is

* ATE RMSE <= max(1.1 x baseline, baseline + 3 mm) and
* RPE (1 frame) translation RMSE and rotation RMSE <= 1.1 x baseline.

It is only meaningful on a frame set that the baseline tracks completely.

## Baselines

The baselines of the CPU ICP (OpenCV `cv::rgbd::ICPOdometry`) were recorded with
`tools/benchmark.sh --baseline` in the CI image (Ubuntu 24.04, OpenCV 4.6, PoCL 5.0 on an AMD
Ryzen 5 7430U), limited to 2 CPUs with 2 PoCL threads.
[benchmarks/baseline](benchmarks/baseline) holds the trajectory, the per-frame CSV and the
summary of every run; `revision` in `summary.txt` names the source revision of a run.

The three runs below were recorded at revision 879ee1c, the first version of the commit that
added `tools/benchmark.sh`, before the pull request was revised; the tag
`benchmark-baselines-879ee1c` keeps this revision. Their executable differs from the revised one
only in the printed precision of the model agreement: 5 decimals instead of 8 significant digits,
which is what their `frames.csv` contains. Poses, failures and the model itself are the same.

| Run | Frames | Tracking failures | ATE RMSE | RPE (1 frame) translation RMSE | RPE (1 frame) rotation RMSE | Frame time median / p95 |
|-----|--------|-------------------|----------|--------------------------------|-----------------------------|-------------------------|
| [fr1/xyz, ICP](benchmarks/baseline/fr1_xyz_icp/summary.txt) | 757 | 0 | 15.69 mm | 3.153 mm | 0.4759° | 1429 / 2014 ms |
| [fr1/xyz, ground truth](benchmarks/baseline/fr1_xyz_groundtruth/summary.txt) | 757 | - | 1.1e-4 mm | 1.4e-4 mm | 6.9e-6° | 1436 / 2153 ms |
| [fr1/desk, ICP](benchmarks/baseline/fr1_desk_icp/summary.txt) | 551 | 141 | 686.6 mm | 32.26 mm | 2.115° | 1299 / 2013 ms |

In ground truth mode the ATE and the RPE only show the rounding of the poses to float.

The CPU ICP does not track fr1/desk through. From frame 134 on it accepts wrong poses: the
motion from frame 133 to 134 is off by 74 mm and 4.1 degrees, the first error of more than 5 cm
or 5 degrees between two tracked frames, while the errors of frames 1 to 133 are at most 20 mm
and 2.3 degrees. Its tracking fails for 141 frames in 16 runs between frames 151 and 460, and
after the failures of frames 301 to 356 the model no longer matches the depth images: from frame
357 on, the mean absolute depth difference of the model agreement is 0.47 to 0.70 m, against at
most 31 mm with ICP on fr1/xyz. The ATE of 0.69 m therefore measures a lost camera rather than
the accuracy of the tracking.

The fr1/xyz ICP run reproduces an earlier measurement of the code before the benchmark tools
were added (ATE RMSE 15.7 mm): no frame failed tracking, so not fusing such frames changes
nothing here, and all 757 positions and the model agreement of every frame are identical. The
orientations differ by at most 7e-7 degrees, because the trajectory is written with quaternions
normalized in float, while the earlier measurement printed them with norms up to 3.9e-7 off 1.

The merge commit that adds these baselines to `main` is tagged `baseline-cpu-icp`. The CI image
of the baselines can be rebuilt from it when `ci/Dockerfile` has moved on to a newer system:

```sh
git checkout baseline-cpu-icp
docker build -t kinfu-ci -f ci/Dockerfile ci
```

The image installs the Ubuntu 24.04 packages that are current when it is built; `summary.txt`
records the OpenCL platform and driver versions to compare with the baselines.

## Running a benchmark

Download the sequences and build the project in release mode:

```sh
python3 data/downloadFreiburg.py
python3 data/downloadFreiburg.py fr1/desk
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

git may not be available where the benchmark runs (e.g. in a container), so the revision is
passed in:

```sh
export KINFU_REVISION=$(git describe --always --dirty)
tools/benchmark.sh data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build/benchmarks/fr1_xyz_icp
tools/benchmark.sh --use-icp 0 data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build/benchmarks/fr1_xyz_groundtruth
tools/benchmark.sh data/rgbd_dataset_freiburg1_desk docs/benchmarks/associations/fr1_desk.txt build/benchmarks/fr1_desk_icp
```

`--max-frames <n>` limits a run to the first n frames for a quick check. `--baseline` marks a
run as a baseline: it refuses `--max-frames`, a build directory that is not configured for
Release, and an unknown revision or one marked `-dirty`. Local changes are only recognized by
this suffix, so pass the revision as `$(git describe --always --dirty)`; a plain commit hash is
not checked.

Timings are only comparable between runs on the same machine with the same OpenCL device and
the same CPU limits. `summary.txt` records the CPUs available to the run (`host.cpus`, from
`nproc`), the CPU limit of its cgroup (`host.cpu_max`, quota and period in µs from
`/sys/fs/cgroup/cpu.max`) and the number of PoCL threads (`env.POCL_CPU_MAX_CU_NUM`). The CI
image limited to 2 CPUs, with as many PoCL threads, gives a reproducible environment:

```sh
docker build -t kinfu-ci -f ci/Dockerfile ci
docker run --rm --cpus=2 -e POCL_CPU_MAX_CU_NUM=2 -e KINFU_REVISION -v "$PWD":/src -w /src kinfu-ci sh -c '
    cmake -S . -B build-ci -DCMAKE_BUILD_TYPE=Release && cmake --build build-ci &&
    tools/benchmark.sh --build-dir build-ci data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build-ci/benchmarks/fr1_xyz_icp'
```
