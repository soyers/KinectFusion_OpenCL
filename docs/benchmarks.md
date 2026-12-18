# Benchmarks

The benchmarks measure the tracking accuracy and the runtime of KinectFusion_OpenCL on fixed
frame sets of the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), so
that revisions can be compared with each other.
[tools/benchmark.sh](../tools/benchmark.sh) runs the executable and evaluates the run,
[tools/compare_benchmark.sh](../tools/compare_benchmark.sh) judges a run against a baseline by
the acceptance rules.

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

`tools/benchmark.sh` passes the camera and all reconstruction parameters explicitly, so that a
change of the defaults of the executable does not change the benchmark:

| Parameter | Value |
|-----------|-------|
| `--fx`, `--fy`, `--cx`, `--cy` | 517.3, 516.5, 318.6, 255.3 pixels (the fr1 camera) |
| `--depth-scale` | 5000 per m |
| `--volume-res` | 256 voxels per side |
| `--volume-size` | 3 m |
| `--depth-min` | 0.01 m |
| `--depth-truncation` | 3 m |
| `--tsdf-max-trunc`, `--tsdf-min-trunc` | 0.03 m |
| `--tsdf-max-weight` | 128 |

`summary.txt` records them as `parameters.*`. The baselines of revision 879ee1c were recorded with
an executable that had the fr1 camera, the depth scale and the minimum depth built in; their
summaries list these values as parameters too, so that every run is compared with them on all
parameters. The baselines were also run with `--normal-deriv-trunc 0.3`, the limit of the vertex
differences that the normals of a frame were computed from (`parameters.normal_deriv_trunc_m`).
The normals now come from the preprocessing of the OpenCL tracking, which has no such parameter, so
later runs do not record it, and they are compared with the baselines with
`--ignore-parameter normal_deriv_trunc_m` (see [Comparing runs](#comparing-runs)). The parameter
did not affect the tracking of the baselines: the CPU ICP computes its own normals from the depth
images, and the measured normals were only shown.

`--tracker` selects the source of the camera poses like for the executable: the ICP of the
pipeline on the OpenCL device (`opencl`, the default), the ICP of OpenCV (`cpu`) or the ground
truth poses (`gt`); `--use-icp 1` and `--use-icp 0`, the older names of `cpu` and `gt`, still
work. The ground truth mode measures the reconstruction and its runtime without tracking errors.
`summary.txt` records the tracker as `tracker`, not as a parameter, because runs of different
trackers on the same parameters are compared with each other, and `parameters.use_icp` as 1 for
both ICPs and 0 for the ground truth, as in the baselines.

## Outputs

The output directory of a run contains:

| File | Content |
|------|---------|
| `log.txt` | the complete output of the executable |
| `trajectory.txt` | the estimated pose `T_volume_camera` of every frame in the volume in the TUM format, none for the frames before the volume is placed or in a discarded placement (see the [README](../README.md#run)); a frame whose tracking failed keeps the pose of the previous frame. `tools/compare_benchmark.sh` needs a pose for every frame |
| `frames.csv` | per frame: tracking success, model agreement (coverage and mean absolute depth difference), the stage timings in ms and the outcome of the tracking by the pipeline (see below) |
| `summary.txt` | `key value` lines: revision, build type, CPU limits and load, OpenCL platform and device, tracker, parameters, number of frames and of tracking failures, the trajectory metrics and the timing statistics |

The columns of `frames.csv` up to `raycast_ms` are those of the baselines, in the same order.
`preprocessing_ms`, `model_pyramid_ms` and `tracking_ms` (see [Speed](#speed)) follow, then the
tracking by the ICP of the pipeline as the executable prints it (`ICP: ...`): `status` (`Ok`,
`NotEnoughCorrespondences`, `Implausible` or `Diverged`), the Gauss-Newton iterations on the
pyramid levels 0 (full resolution) to 2, and of the last reduction the `inliers`, the
`valid_points` (the current points with a vertex and a normal; on level 0 at least 10% of them
must be inliers), the point-to-plane `rmse_m` of the inliers, the `min_eigenvalue_ratio` and the
`constrained_directions` of the normal equations and whether level 0 `converged` before its last
iteration (see `IcpStatistics` in [icp.hpp](../src/kinfu/include/kinfu/icp.hpp)). These columns
are empty for the frames that the pipeline did not track: with the trackers `cpu` and `gt`, and
the frames that place the volume or have too few valid depths to place it. A frame that was not
fused has no times of the fusion (`tsdf_integration_ms`, `raycast_ms`, `model_pyramid_ms`), with
every tracker.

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
  the ATE and the RPE with the held pose of the previous frame. `compare_benchmark.sh`
  evaluates the trajectory of the tracked frames only, without the held poses, where the
  acceptance rules say so.
* Model agreement (`coverage`, `mean_abs_depth_diff_m` in `frames.csv`): the fraction of the
  valid measured depths of a frame for which the model has a depth, and the mean absolute
  difference of these depths. The model is raycast from the estimated pose of the frame after
  the frame has been fused, so the model agreement shows how consistent the model is with the
  frame it has just fused, not how accurate the pose or the model is: a frame fused at a
  wrong pose agrees with the model it has changed. A frame whose tracking failed is not fused
  and has no model agreement. The executable prints it with 8 significant digits.
* Timings (`timing.<stage>.median_ms`, `timing.<stage>.p95_ms`): wall clock time per frame,
  measured after all OpenCL work of the stage has finished. `frame` covers the whole frame
  from reading the images to the model agreement, `tsdf_integration` and `raycast` the kernels,
  `preprocessing` the upload and conversion of the frame and its vertex and normal pyramid, and
  `model_pyramid` the pyramid of the raycast model. With the CPU ICP, `icp` is not only the
  ICP: it also includes the conversion of the raw depth image into metres on the host
  (`metricDepth`) and the conversion of the color image to gray (`cv::cvtColor`). With the ICP of
  the pipeline, `icp` is the tracking of the frame against the model pyramid, without the
  preprocessing and the model pyramid, which the pipeline needs for the tracking only.
  `tracking` is the time of the tracking of a frame with either ICP (see [Speed](#speed)).
  Every statistic covers the frames that have the time: a frame that was not fused has no
  times of the fusion, and only the tracked frames have an ICP time with the ICP of the
  pipeline.
  The first 10 frames are excluded, they include the program setup; the p95 uses the nearest
  rank method. The load of the host before and after the run (`host.loadavg_start`,
  `host.loadavg_end`, the averages over 1, 5 and 15 minutes of `/proc/loadavg`) shows whether
  other work disturbed the timings.

## Acceptance rules

A change that must not change the tracking behaviour, or not make it worse, is compared with the
[baselines](#baselines) by `tools/compare_benchmark.sh`, which prints PASS or FAIL for every rule
(see [Comparing runs](#comparing-runs)). The common acceptance rule for the accuracy is

* ATE RMSE <= max(1.1 x baseline, baseline + 3 mm) and
* RPE (1 frame) translation RMSE and rotation RMSE <= 1.1 x baseline.

It is only meaningful on a frame set that the baseline tracks completely. The CPU ICP of the
baselines tracks fr1/xyz completely, but it loses the camera on fr1/desk, so the rules depend on
the frame set. Both use the jump detector: a jump is a pair of consecutive frames of the
trajectory of the tracked frames (without the frames whose tracking failed) whose RPE is above
5 cm or 5 degrees.

### fr1/xyz

ICP runs (`--rules xyz`, rule names in parentheses):

* the common acceptance rule (`ate`, `rpe1.translation`, `rpe1.rotation`),
* RPE (1 frame) p99 of the translation and of the rotation <= 1.1 x baseline
  (`rpe1.translation.p99`, `rpe1.rotation.p99`),
* no tracking failure (`failures`),
* no jump (`jumps`).

Ground truth runs (`--rules groundtruth`): the model agreement of every frame within 1e-3 of the
coverage (`agreement.coverage`) and within 0.5 mm of the mean absolute depth difference
(`agreement.depth`) of the baseline, and the same frames fused (`tracking`).

### fr1/desk

With the 3 m volume of the benchmarks, the camera of fr1/desk turns to parts of the scene that
are outside of the volume: in the ground truth run, the coverage falls to 0.41 at frame 151 and
to 0.11 at frame 244, about the share of the measured points that lies inside the volume (see
[Baselines](#baselines)). The CPU ICP accepts wrong poses from frame 134 on and fails from frame
151 on, so the ATE, the RPE and the failures of the whole run measure this volume limit rather
than the tracker. The rules (`--rules desk`) judge the frames before the loss and the time to the
loss:

* D1, prefix gate: the fr1/xyz rules for ICP runs on frames 0 to 129 (`D1.*`). The pipeline is
  causal and deterministic, so they are evaluated on the first 130 poses of the whole run. With
  the baseline (ATE 22.95 mm, RPE (1 frame) RMSE 5.885 mm and 0.784 degrees, p99 16.65 mm and
  2.085 degrees) this means: no failure, ATE <= 25.95 mm, RPE (1 frame) RMSE <= 6.47 mm and 0.863
  degrees, p99 <= 18.3 mm and 2.29 degrees, no jump.
* D2, time to loss: the first loss event of the whole run, a tracking failure or a jump, must not
  come earlier than in the baseline, where it is the jump to frame 134 (`D2.loss`).
* D3: the ATE, the RPE, the tracking failures and the mean model agreement of the whole run are
  reported (`INFO D3`), not judged. They are read next to the coverage of the ground truth run
  (mean 0.76 over the whole run, 0.11 at frame 244).
* D4: ground truth runs are compared like on fr1/xyz (`--rules groundtruth`), with the ground
  truth baseline of fr1/desk. Where the scene leaves the volume, they exercise the paths of the
  reconstruction at the volume border, which fr1/xyz does not reach.

### Speed

The timings of the baselines were measured with PoCL on 2 CPUs. They are no reference for an
OpenCL tracker on a GPU, for example for the gate that an OpenCL ICP on the integrated GPU must be
faster than the CPU ICP on the same host. Two trackers are compared in speed by measuring both
interleaved in one session on the same host, for example alternating runs on the same frame set,
so that the load and the clock of the host affect both alike. The time of the CPU ICP is
`timing.icp`, which includes the conversion of the depth image and `cv::cvtColor` (see
[Metrics](#metrics)); the time of another tracker has to include everything it needs per
frame as well: for the ICP of the pipeline the `preprocessing_ms`, `icp_ms` and
`model_pyramid_ms` of `frames.csv`. `tracking_ms` and `timing.tracking` are that time for
either ICP: `icp_ms` for the CPU ICP and the sum of the three for the ICP of the pipeline, of
the frames that it tracked.

## Baselines

The baselines of the CPU ICP (OpenCV `cv::rgbd::ICPOdometry`) were recorded with
`tools/benchmark.sh --baseline` in the CI image (Ubuntu 24.04, OpenCV 4.6, PoCL 5.0 on an AMD
Ryzen 5 7430U), limited to 2 CPUs with 2 PoCL threads.
[benchmarks/baseline](benchmarks/baseline) holds the trajectory, the per-frame CSV and the
summary of every run; `revision` in `summary.txt` names the source revision of a run.

The runs come from two revisions:

* fr1/xyz with ICP and in ground truth mode, fr1/desk with ICP: revision 879ee1c, the first
  version of the commit that added `tools/benchmark.sh`, before the pull request was revised;
  the tag `benchmark-baselines-879ee1c` keeps this revision. Their executable differs from the
  revised one only in the printed precision of the model agreement: 5 decimals instead of 8
  significant digits, which is what their `frames.csv` contains. Poses, failures and the model
  itself are the same: fr1/desk with ICP at revision ae3c52f writes the same trajectory bit for
  bit, fails in the same 141 frames, and its model agreement rounds to the values of the
  baseline in all 410 fused frames.
* fr1/desk in ground truth mode: revision ae3c52f, the commit that added
  `tools/compare_benchmark.sh`, with the model agreement in 8 significant digits.

| Run | Frames | Tracking failures | ATE RMSE | RPE (1 frame) translation RMSE | RPE (1 frame) rotation RMSE | Frame time median / p95 |
|-----|--------|-------------------|----------|--------------------------------|-----------------------------|-------------------------|
| [fr1/xyz, ICP](benchmarks/baseline/fr1_xyz_icp/summary.txt) | 757 | 0 | 15.69 mm | 3.153 mm | 0.4759° | 1429 / 2014 ms |
| [fr1/xyz, ground truth](benchmarks/baseline/fr1_xyz_groundtruth/summary.txt) | 757 | - | 1.1e-4 mm | 1.4e-4 mm | 6.9e-6° | 1436 / 2153 ms |
| [fr1/desk, ICP](benchmarks/baseline/fr1_desk_icp/summary.txt) | 551 | 141 | 686.6 mm | 32.26 mm | 2.115° | 1299 / 2013 ms |
| [fr1/desk, ground truth](benchmarks/baseline/fr1_desk_groundtruth/summary.txt) | 551 | - | 1.1e-4 mm | 1.2e-4 mm | 8.2e-6° | 1304 / 1706 ms |

In ground truth mode the ATE and the RPE only show the rounding of the poses to float.

The model agreement shows how consistent the model is with the frame it has just fused, not
how accurate the poses are (see [Metrics](#metrics)): the mean absolute depth difference of
frames 0 to 99 of fr1/desk is 22.3 mm with the ground truth poses and 9.0 mm with the CPU ICP,
over all frames of fr1/xyz 33.6 mm and 10.4 mm.

The ground truth run of fr1/desk shows the limit of the volume. The volume is centered on the
points of the first frame and reaches 1.5 m from its center along each axis. The camera leaves
this cube at frame 56 and returns at frame 437, it is outside of it in 381 of the 551 frames, and
the scene it looks at moves out of the volume as well. The coverage of a frame follows the share
of its measured points (depth up to 3 m) that lie inside the volume, computed from the depth
images and the ground truth poses on every 8th pixel of every 8th row: they differ by 0.02 on
average, with a correlation of 0.995. The coverage is 0.85 on average over frames 0 to 149 and
drops to 0.41 at frames 151 and 152, when 42% of the points are inside. At frame 244 it reaches
its minimum of 0.11, with 9% of the points inside; frames 231 to 265 stay below 0.3. Over the
whole frame set 78% of the measured points are inside the volume, 89% over frames 0 to 129.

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

## Comparing runs

`tools/compare_benchmark.sh` compares a run with a baseline, both output directories of
`tools/benchmark.sh` on the same frame set with the same parameters:

```sh
tools/compare_benchmark.sh --rules xyz|desk|groundtruth [--prefix <n>] [--data-dir <dir>] [--build-dir <dir>] [--ignore-parameter <name>]... <baseline dir> <candidate dir>
```

The header names the tracker of each run, `cpu` or `gt` by `parameters.use_icp` for the runs
recorded before `summary.txt` had the key `tracker`. It reads only `trajectory.txt`,
`frames.csv` and `summary.txt` of the runs, the model agreement in any number format (the
baselines of revision 879ee1c have 5 decimals), and the `groundtruth.txt` of the sequence in the
data directory (default `data`). Both trajectories are evaluated with the
`kinfu_evaluate_trajectory` of the build directory (default `build/release`, that of the
`release` preset); the trajectory of the tracked frames and the first frames for D1 are cut out
of `trajectory.txt` with the tracking status of `frames.csv`, and the first jump is found by
bisection over the number of poses evaluated. The exit code is 0 if all rules pass, 1 if a rule
fails and 2 for invalid arguments or runs that can not be compared.

The runs must have the same frame set (`dataset`, `frame_set.cksum`) and the same parameters
(`parameters.*`); a parameter that only one of them records is a difference as well, so that a
value is never assumed for a run. `--ignore-parameter <name>` exempts `parameters.<name>` from
this check, for example a parameter that a later revision no longer has, and prints its values
(`INFO parameter <name> ignored: baseline <value>, candidate <value>`, `(not recorded)` for a
missing one). The option can be given more than once; a name that neither run records is an
error. The baselines themselves are never edited.

`--prefix <n>` changes the 130 frames of D1. D1 requires no failure and no jump, so the prefix
must end before the first loss event of the baseline, or the baseline would fail against itself:
for the fr1/desk baseline, which loses the camera at frame 134, `<n>` can be at most 134. The
script exits with 2 for a longer prefix.

A baseline compared with itself passes all rules:

```
$ tools/compare_benchmark.sh --rules xyz docs/benchmarks/baseline/fr1_xyz_icp docs/benchmarks/baseline/fr1_xyz_icp
rules xyz
baseline docs/benchmarks/baseline/fr1_xyz_icp (revision 879ee1c, tracker cpu, 757 frames)
candidate docs/benchmarks/baseline/fr1_xyz_icp (revision 879ee1c, tracker cpu, 757 frames)
PASS failures: 0 tracking failures (baseline 0)
PASS ate: ATE RMSE 15.69 mm, limit 18.69 mm (baseline 15.69 mm)
PASS rpe1.translation: RPE (1 frame) translation RMSE 3.153 mm, limit 3.468 mm (baseline 3.153 mm)
PASS rpe1.rotation: RPE (1 frame) rotation RMSE 0.4759 deg, limit 0.5234 deg (baseline 0.4759 deg)
PASS rpe1.translation.p99: RPE (1 frame) translation p99 8.47 mm, limit 9.318 mm (baseline 8.47 mm)
PASS rpe1.rotation.p99: RPE (1 frame) rotation p99 1.184 deg, limit 1.303 deg (baseline 1.184 deg)
PASS jumps: largest RPE (1 frame) of the tracked frames 9.519 mm, 1.704 deg, limit 50 mm, 5 deg
RESULT PASS

$ tools/compare_benchmark.sh --rules desk docs/benchmarks/baseline/fr1_desk_icp docs/benchmarks/baseline/fr1_desk_icp
rules desk
baseline docs/benchmarks/baseline/fr1_desk_icp (revision 879ee1c, tracker cpu, 551 frames)
candidate docs/benchmarks/baseline/fr1_desk_icp (revision 879ee1c, tracker cpu, 551 frames)
PASS D1.failures: 0 tracking failures in frames 0-129 (baseline 0)
PASS D1.ate: ATE RMSE in frames 0-129 22.95 mm, limit 25.95 mm (baseline 22.95 mm)
PASS D1.rpe1.translation: RPE (1 frame) translation RMSE in frames 0-129 5.885 mm, limit 6.474 mm (baseline 5.885 mm)
PASS D1.rpe1.rotation: RPE (1 frame) rotation RMSE in frames 0-129 0.7844 deg, limit 0.8629 deg (baseline 0.7844 deg)
PASS D1.rpe1.translation.p99: RPE (1 frame) translation p99 in frames 0-129 16.65 mm, limit 18.32 mm (baseline 16.65 mm)
PASS D1.rpe1.rotation.p99: RPE (1 frame) rotation p99 in frames 0-129 2.085 deg, limit 2.293 deg (baseline 2.085 deg)
PASS D1.jumps: largest RPE (1 frame) of the tracked frames in frames 0-129 16.74 mm, 2.202 deg, limit 50 mm, 5 deg
PASS D2.loss: first loss event frame 134 (jump of the tracked poses), baseline frame 134 (jump of the tracked poses)
INFO D3 baseline: 141 tracking failures, ATE RMSE 686.6 mm, RPE (1 frame) RMSE 32.26 mm / 2.115 deg, mean coverage 0.8399 and mean absolute depth difference 281.7 mm of 410 fused frames
INFO D3 candidate: 141 tracking failures, ATE RMSE 686.6 mm, RPE (1 frame) RMSE 32.26 mm / 2.115 deg, mean coverage 0.8399 and mean absolute depth difference 281.7 mm of 410 fused frames
RESULT PASS

$ tools/compare_benchmark.sh --rules groundtruth docs/benchmarks/baseline/fr1_desk_groundtruth docs/benchmarks/baseline/fr1_desk_groundtruth
rules groundtruth
baseline docs/benchmarks/baseline/fr1_desk_groundtruth (revision ae3c52f, tracker gt, 551 frames)
candidate docs/benchmarks/baseline/fr1_desk_groundtruth (revision ae3c52f, tracker gt, 551 frames)
PASS tracking: 551 frames with model agreement in both runs
PASS agreement.coverage: largest coverage difference 0 (frame 0), limit 0.001
PASS agreement.depth: largest difference of the mean absolute depth difference 0 mm (frame 0), limit 0.5 mm
RESULT PASS
```

A run of fr1/desk with ICP at revision ae3c52f, whose model agreement has 8 significant digits,
passes all rules against the baseline of revision 879ee1c with the same output as the baseline
against itself, apart from the candidate line.

## Running a benchmark

Download the sequences and build the project with the `release` preset, into `build/release`
where `tools/benchmark.sh` and `tools/compare_benchmark.sh` look for it by default:

```sh
python3 data/downloadFreiburg.py
python3 data/downloadFreiburg.py fr1/desk
cmake --preset release
cmake --build --preset release
```

git may not be available where the benchmark runs (e.g. in a container), so the revision is
passed in:

```sh
export KINFU_REVISION=$(git describe --always --dirty)
tools/benchmark.sh --tracker opencl data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build/benchmarks/fr1_xyz_opencl
tools/benchmark.sh --tracker cpu data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build/benchmarks/fr1_xyz_icp
tools/benchmark.sh --tracker gt data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build/benchmarks/fr1_xyz_groundtruth
tools/benchmark.sh --tracker opencl data/rgbd_dataset_freiburg1_desk docs/benchmarks/associations/fr1_desk.txt build/benchmarks/fr1_desk_opencl
tools/benchmark.sh --tracker cpu data/rgbd_dataset_freiburg1_desk docs/benchmarks/associations/fr1_desk.txt build/benchmarks/fr1_desk_icp
tools/benchmark.sh --tracker gt data/rgbd_dataset_freiburg1_desk docs/benchmarks/associations/fr1_desk.txt build/benchmarks/fr1_desk_groundtruth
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
docker build -t kinfu-ci:26.04 --target base -f ci/Dockerfile ci
docker run --rm --cpus=2 -e POCL_CPU_MAX_CU_NUM=2 -e KINFU_REVISION -v "$PWD":/src -w /src kinfu-ci:26.04 sh -c '
    cmake --preset release && cmake --build --preset release &&
    tools/benchmark.sh --tracker cpu data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build/benchmarks/fr1_xyz_icp'
```

The container builds into `build/release` as well. CMake refuses to reuse a build directory that
was configured outside of the container, where the source tree has another path; remove it first.

## Results of later revisions

This section holds runs of later revisions, judged against the [baselines](#baselines) with
`tools/compare_benchmark.sh`. Their outputs are not committed; the baselines stay the reference.

### 2026-12-17: Ubuntu 26.04 toolchain, revision 51ccbb0

The move of the build environment from Ubuntu 24.04 to Ubuntu 26.04 must not change the tracking.
It brings GCC 15.2 instead of 13, OpenCV 4.10 instead of 4.6 (whose `cv::rgbd::ICPOdometry` is
the CPU ICP), PoCL 6.0 with LLVM 18 instead of PoCL 5.0 with LLVM 16, and the project now lets
Eigen 3.4 vectorize and is built as C++20. The four runs were made with `tools/benchmark.sh` and
the `release` preset in the image `kinfu-ci:26.04` of `ci/Dockerfile` (target `base`), on the
machine of the baselines, limited to 2 CPUs with 2 PoCL threads, two runs at a time. That image
was built from an earlier version of `ci/install-deps.sh`, which also installed `libcli11-dev`, a
header-only library that this revision does not use. The outputs name revision 5303957, the
version of commit 51ccbb0 before a comment in `.github/workflows/ci.yml` was reworded; neither
the build nor the runs read that file. The runs pass all rules:

```
$ tools/compare_benchmark.sh --rules xyz docs/benchmarks/baseline/fr1_xyz_icp build/benchmarks/fr1_xyz_icp
rules xyz
baseline docs/benchmarks/baseline/fr1_xyz_icp (revision 879ee1c, 757 frames)
candidate build/benchmarks/fr1_xyz_icp (revision 5303957, 757 frames)
PASS failures: 0 tracking failures (baseline 0)
PASS ate: ATE RMSE 15.69 mm, limit 18.69 mm (baseline 15.69 mm)
PASS rpe1.translation: RPE (1 frame) translation RMSE 3.152 mm, limit 3.468 mm (baseline 3.153 mm)
PASS rpe1.rotation: RPE (1 frame) rotation RMSE 0.4758 deg, limit 0.5234 deg (baseline 0.4759 deg)
PASS rpe1.translation.p99: RPE (1 frame) translation p99 8.461 mm, limit 9.318 mm (baseline 8.47 mm)
PASS rpe1.rotation.p99: RPE (1 frame) rotation p99 1.185 deg, limit 1.303 deg (baseline 1.184 deg)
PASS jumps: largest RPE (1 frame) of the tracked frames 9.497 mm, 1.701 deg, limit 50 mm, 5 deg
RESULT PASS

$ tools/compare_benchmark.sh --rules groundtruth docs/benchmarks/baseline/fr1_xyz_groundtruth build/benchmarks/fr1_xyz_groundtruth
rules groundtruth
baseline docs/benchmarks/baseline/fr1_xyz_groundtruth (revision 879ee1c, 757 frames)
candidate build/benchmarks/fr1_xyz_groundtruth (revision 5303957, 757 frames)
PASS tracking: 757 frames with model agreement in both runs
PASS agreement.coverage: largest coverage difference 1.15e-05 (frame 537), limit 0.001
PASS agreement.depth: largest difference of the mean absolute depth difference 0.00922 mm (frame 516), limit 0.5 mm
RESULT PASS

$ tools/compare_benchmark.sh --rules desk docs/benchmarks/baseline/fr1_desk_icp build/benchmarks/fr1_desk_icp
rules desk
baseline docs/benchmarks/baseline/fr1_desk_icp (revision 879ee1c, 551 frames)
candidate build/benchmarks/fr1_desk_icp (revision 5303957, 551 frames)
PASS D1.failures: 0 tracking failures in frames 0-129 (baseline 0)
PASS D1.ate: ATE RMSE in frames 0-129 22.94 mm, limit 25.95 mm (baseline 22.95 mm)
PASS D1.rpe1.translation: RPE (1 frame) translation RMSE in frames 0-129 5.886 mm, limit 6.474 mm (baseline 5.885 mm)
PASS D1.rpe1.rotation: RPE (1 frame) rotation RMSE in frames 0-129 0.7845 deg, limit 0.8629 deg (baseline 0.7844 deg)
PASS D1.rpe1.translation.p99: RPE (1 frame) translation p99 in frames 0-129 16.65 mm, limit 18.32 mm (baseline 16.65 mm)
PASS D1.rpe1.rotation.p99: RPE (1 frame) rotation p99 in frames 0-129 2.085 deg, limit 2.293 deg (baseline 2.085 deg)
PASS D1.jumps: largest RPE (1 frame) of the tracked frames in frames 0-129 16.75 mm, 2.202 deg, limit 50 mm, 5 deg
PASS D2.loss: first loss event frame 134 (jump of the tracked poses), baseline frame 134 (jump of the tracked poses)
INFO D3 baseline: 141 tracking failures, ATE RMSE 686.6 mm, RPE (1 frame) RMSE 32.26 mm / 2.115 deg, mean coverage 0.8399 and mean absolute depth difference 281.7 mm of 410 fused frames
INFO D3 candidate: 23 tracking failures, ATE RMSE 297.6 mm, RPE (1 frame) RMSE 15.58 mm / 1.489 deg, mean coverage 0.8887 and mean absolute depth difference 59.11 mm of 528 fused frames
RESULT PASS

$ tools/compare_benchmark.sh --rules groundtruth docs/benchmarks/baseline/fr1_desk_groundtruth build/benchmarks/fr1_desk_groundtruth
rules groundtruth
baseline docs/benchmarks/baseline/fr1_desk_groundtruth (revision ae3c52f, 551 frames)
candidate build/benchmarks/fr1_desk_groundtruth (revision 5303957, 551 frames)
PASS tracking: 551 frames with model agreement in both runs
PASS agreement.coverage: largest coverage difference 4.17e-05 (frame 252), limit 0.001
PASS agreement.depth: largest difference of the mean absolute depth difference 0.15 mm (frame 240), limit 0.5 mm
RESULT PASS
```

| Run | Tracking failures | ATE RMSE | RPE (1 frame) translation RMSE | RPE (1 frame) rotation RMSE |
|-----|-------------------|----------|--------------------------------|-----------------------------|
| fr1/xyz, ICP | 0 (0) | 15.69 mm (15.69 mm) | 3.152 mm (3.153 mm) | 0.4758° (0.4759°) |
| fr1/xyz, ground truth | - | 1.0e-4 mm (1.1e-4 mm) | 1.3e-4 mm (1.4e-4 mm) | 7.0e-6° (6.9e-6°) |
| fr1/desk, ICP | 23 (141) | 297.6 mm (686.6 mm) | 15.58 mm (32.26 mm) | 1.489° (2.115°) |
| fr1/desk, ground truth | - | 1.1e-4 mm (1.1e-4 mm) | 1.3e-4 mm (1.2e-4 mm) | 8.5e-6° (8.2e-6°) |

The values of the baselines are in parentheses.

On fr1/xyz the margins are wide. The ATE and RPE (1 frame) RMSE values of the ICP run are within
0.04% of the baseline; its poses differ from those of the baseline by at most 0.52 mm and 0.046°
(frame 220), its model agreement by at most 1.8e-4 in the coverage and 0.09 mm in the mean
absolute depth difference. The model agreement of the ground truth run, rounded to the 5
decimals of the baseline, is the same as in the baseline in 699 of the 757 frames and differs by
one unit of the last decimal in the others.

In the ground truth run of fr1/desk (D4), the poses differ from those of the baseline by at most
3e-7 m, the rounding of float. The model agreement differs most in frames 233 to 263, where the
scene has left the volume and the coverage is between 0.11 and 0.28: by up to 0.15 mm in the
mean absolute depth difference (frame 240, 30% of the limit) and 4.2e-5 in the coverage (frame
252). In frames 0 to 149 the differences are at most 0.006 mm and 2.7e-5.

On fr1/desk with ICP, the prefix gate D1 and the time to loss D2 pass with the numbers of the
baseline: up to frame 139 the poses agree with the baseline within 0.29 mm and 0.014°, and the
run makes the same jump to frame 134, the first loss event of the baseline. From frame 140 on,
while the scene leaves the volume (the coverage of the ground truth run falls from 0.78 at frame
139 to 0.41 at frame 151), the two runs part:

* The position differs from the baseline by 7.9 mm at frame 140, by 0.3 to 1.7 mm in frames 141
  to 146 and by 11 mm and 22 mm at frames 147 and 148.
* At frames 147 and 148 the mean absolute depth difference of the model agreement rises above
  0.09 m in both runs (0.103 and 0.136 m in the baseline, 0.091 and 0.120 m in this run, against
  at most 0.054 m in the frames before).
* The tracking fails first at frame 149 instead of 151. From there the runs take different paths:
  this run fails in 23 frames in 3 runs (frames 149 to 153, 297 to 312 and 322 to 323) instead
  of 141 frames in 16 runs between frames 151 and 460, and the mean absolute depth difference of
  its model agreement stays below 0.21 m instead of reaching 0.70 m.

The better numbers of the whole run (D3: ATE RMSE 297.6 mm instead of 686.6 mm) are therefore not
a dependable improvement. Where and how often the CPU ICP loses the camera after frame 139
depends on small numerical differences, here those of the new toolchain, and later changes can
move these numbers in either direction. This is why the desk rules judge the frames before the
loss (D1) and the time to the loss (D2) and only report the whole run (D3).

The timings, for information, with those of the baselines in parentheses and the load average
(1 minute) of the machine at the start and at the end of the run:

| Run | Frame time median / p95 | `icp` median / p95 | Load average |
|-----|-------------------------|--------------------|--------------|
| fr1/xyz, ICP | 1642 / 2350 ms (1429 / 2014 ms) | 61.8 / 123.8 ms (44.3 / 85.5 ms) | 9.3 / 23.3 |
| fr1/xyz, ground truth | 1360 / 1805 ms (1436 / 2153 ms) | - | 19.3 / 11.8 |
| fr1/desk, ICP | 1574 / 2187 ms (1299 / 2013 ms) | 60.0 / 115.3 ms (38.1 / 85.1 ms) | 9.3 / 23.3 |
| fr1/desk, ground truth | 1234 / 1733 ms (1304 / 1706 ms) | - | 21.8 / 18.8 |

The machine (12 hardware threads) ran other jobs at the same time, so these differences are not
attributed to the toolchain: the frame times are 15% above the baseline in the ICP run of fr1/xyz
but 5% below it in the ground truth runs. The frame times of fr1/desk with ICP can not be compared
with the baseline at all, because a frame whose tracking fails is neither fused nor raycast, and
the two runs fuse 528 and 410 frames. The `icp` times are 40% (fr1/xyz) and 57% (fr1/desk) above
those of the baselines; trackers are compared in speed by runs interleaved in one session (see
[Speed](#speed)), not with these numbers.
