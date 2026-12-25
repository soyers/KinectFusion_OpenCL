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
pipeline on the OpenCL device (`opencl`, the default) or the ground truth poses (`gt`). The ground
truth mode measures the reconstruction and its runtime without tracking errors. The baselines
were recorded with the ICP of OpenCV, which `tools/benchmark.sh` no longer runs (see
[Baselines](#baselines)). `summary.txt` records the tracker as `tracker`, not as a parameter,
because runs of different trackers on the same parameters are compared with each other.

`tools/benchmark.sh` runs the executable with `--no-relocalization`, as in the revisions before it had
a search for the camera: the benchmark judges the tracking, and a frame whose camera the search finds
counts as tracked. With `--relocalization` it searches, like the executable by default;
`tools/compare_benchmark.sh` does not judge such a run. `summary.txt`
records it as `relocalization` and the number of frames whose camera was found as `frames.relocalized`.

`parameters.use_icp` is a frozen compatibility key: 1 for a run of an ICP (the OpenCL ICP, and the
CPU ICP in the committed baselines), 0 for the ground truth. It is older than `tracker`. The
baselines have it and no `tracker`, and `tools/compare_benchmark.sh` checks that the runs it
compares agree in it, so `tools/benchmark.sh` still writes it. Do not remove it.

## Outputs

The output directory of a run contains:

| File | Content |
|------|---------|
| `log.txt` | the complete output of the executable |
| `trajectory.txt` | the estimated pose `T_volume_camera` of every frame in the volume in the TUM format, none for the frames before the volume is placed or in a discarded placement (see the [README](../README.md#run)); a frame whose tracking failed keeps the pose of the previous frame if the placement stays. `tools/compare_benchmark.sh` needs a pose for every frame |
| `frames.csv` | per frame: tracking success, model agreement (coverage and mean absolute depth difference), the stage timings in ms and the outcome of the tracking by the pipeline (see below) |
| `summary.txt` | `key value` lines: revision, build type, CPU limits and load, OpenCL platform and device, tracker, relocalization, parameters, number of frames, of tracking failures and of relocalized frames, the trajectory metrics and the timing statistics |

The columns of `frames.csv` up to `raycast_ms` are those of the baselines, in the same order.
`preprocessing_ms`, `model_pyramid_ms` and `tracking_ms` (see [Speed](#speed)) follow, then the
tracking by the ICP of the pipeline as the executable prints it (`ICP: ...`): `status` (`Ok`,
`NotEnoughCorrespondences`, `Implausible` or `Diverged`), the Gauss-Newton iterations on the
pyramid levels 0 (full resolution) to 2, and of the last reduction the `inliers`, the
`valid_points` (the current points with a vertex and a normal; on level 0 at least 10% of them
must be inliers), the point-to-plane `rmse_m` of the inliers, the `min_eigenvalue_ratio` and the
`constrained_directions` of the normal equations and whether the last update on level 0 was small
enough to end it, `converged` (see `IcpStatistics` in [icp.hpp](../src/kinfu/include/kinfu/icp.hpp)). These columns and
the times of the tracking (`icp_ms`, `model_pyramid_ms`, `tracking_ms`) are empty for the frames
that the pipeline did not track: with the tracker `gt`, and the frames that place the volume or
have too few valid depths to place it. A frame that was not fused has no times of the fusion
(`tsdf_integration_ms`, `raycast_ms`), with every tracker.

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
  `preprocessing` the upload and conversion of the frame and, for a frame that the pipeline tracks,
  its vertex and normal pyramid, and `model_pyramid` the pyramid of the raycast model that such a
  frame is tracked against. `icp` is the ICP between the two pyramids, without their computation;
  `tracking` is the time of the tracking of a frame, which includes it (see [Speed](#speed)). In the
  baselines, which were recorded with the CPU ICP, `icp` is not only
  the ICP: it also includes the conversion of the raw depth image into metres on the host and the
  conversion of the color image to gray (`cv::cvtColor`). Every statistic
  covers the frames that have the time: a frame that was not fused has no times of the fusion,
  and only the frames that the pipeline tracked have times of the ICP and of the model pyramid. With
  the ground truth poses, no frame has them and the statistics of `icp`, `model_pyramid` and
  `tracking` are `nan`. The ground truth runs that this document records from 2026-12-18 to 2026-12-22
  computed both pyramids for every frame, so their times of `frame` and `preprocessing` are not
  comparable with later ones.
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
OpenCL tracker on a GPU, for example for the gate that the OpenCL ICP on the integrated GPU had to
meet against the CPU ICP on the same host. Two revisions or trackers are compared in speed by
measuring both interleaved in one session on the same host, for example alternating runs on the
same frame set, so that the load and the clock of the host affect both alike. The time of the
tracking has to include everything the tracker needs per frame: for the ICP of the pipeline the
`preprocessing_ms`, `icp_ms` and `model_pyramid_ms` of `frames.csv`. `tracking_ms` and
`timing.tracking` are their sum, of the frames that the pipeline tracked. The CPU ICP of the
baselines was timed by `timing.icp`, which includes the conversion of the depth image and
`cv::cvtColor` (see [Metrics](#metrics)).

## Baselines

The baselines of the CPU ICP (OpenCV `cv::rgbd::ICPOdometry`) were recorded with
`tools/benchmark.sh --baseline` in the CI image (Ubuntu 24.04, OpenCV 4.6, PoCL 5.0 on an AMD
Ryzen 5 7430U), limited to 2 CPUs with 2 PoCL threads.
[benchmarks/baseline](benchmarks/baseline) holds the trajectory, the per-frame CSV and the
summary of every run; `revision` in `summary.txt` names the source revision of a run.

The CPU ICP does not exist any more: `kinect_fusion` has no `--tracker cpu` and `tools/benchmark.sh`
no `--tracker cpu` and no `--use-icp`. The baselines of its runs stay, as the reference that the
OpenCL ICP is judged against, and so does `parameters.use_icp` in the summaries, which
`tools/benchmark.sh` still writes (1 for `--tracker opencl`, 0 for `--tracker gt`) because
`tools/compare_benchmark.sh` compares the parameters of two runs. To record a CPU ICP run again,
build the last revision that has it, commit b8469849d9edf5e5eff2f62163079ef7e10ea85f (the tag
`last-cpu-icp` names it), with the image of `ci/Dockerfile`: `libopencv-dev` of Ubuntu 26.04
brings the `rgbd` module of opencv_contrib that this revision links. The tag `baseline-cpu-icp`
is the last revision for Ubuntu 24.04, the system of the baselines below.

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
tools/benchmark.sh --tracker gt data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build/benchmarks/fr1_xyz_groundtruth
tools/benchmark.sh --tracker opencl data/rgbd_dataset_freiburg1_desk docs/benchmarks/associations/fr1_desk.txt build/benchmarks/fr1_desk_opencl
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
    tools/benchmark.sh --tracker opencl data/rgbd_dataset_freiburg1_xyz docs/benchmarks/associations/fr1_xyz.txt build/benchmarks/fr1_xyz_opencl'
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

### 2026-12-18: OpenCL ICP, revision 20c38ba

The ICP of the pipeline on the OpenCL device (`--tracker opencl`) replaces the ICP of OpenCV as the
default tracker. The gate for that compares three runs on each frame set: the [baseline](#baselines)
of the CPU ICP, the CPU ICP of this revision and the OpenCL ICP of this revision. They are judged by
`tools/compare_benchmark.sh` with the rules of [fr1/xyz](#fr1xyz) and [fr1/desk](#fr1desk), and the
two ICPs are compared in speed by runs interleaved on the same machine (see [Speed](#speed)). The
runs were made with `tools/benchmark.sh` and the `release` preset in the images of `ci/Dockerfile`,
limited to 2 CPUs, on the machine of the baselines, on two OpenCL devices, at revision 20c38ba (tree
1e6c543), the commit "Add golden outputs of the OpenCL ICP". The outputs name revision 06975d0,
the tag `benchmark-gate-06975d0`: the version of that commit that the gate measured, before tests
were added to it and to earlier commits. The tag and the commit have the same program:
`git diff benchmark-gate-06975d0 20c38ba -- . ':!tests'` is empty. The two commits after it change
no output of these runs: the discard of a provisional placement of the volume concerns only a
frame that fails before any later frame is fused into the volume, and in every run the first frame
places the volume and the second is fused; the switch of the default tracker changes the defaults of
the program and of `tools/benchmark.sh`, the test that relied on them, comments and documentation,
not the tracking. The devices:

* PoCL: the target `base`, PoCL 6.0 (package 6.0-7build1, LLVM 18.1.8) with 2 threads, the device
  of the baselines;
* the integrated GPU: the target `gpu`, AMD Radeon Graphics (renoir) with Mesa 26.2.4 (rusticl,
  radeonsi, package `mesa-opencl-icd` 26.2.4-1ubuntu1~26.04.1), `libclc-22` 22.1.2 and Linux
  7.0.0, selected with `RUSTICL_ENABLE=radeonsi` and `KINFU_OPENCL_DEVICE=radeonsi`. rusticl warns
  that it does not find the libclc patched by Mesa ("Patched Mesa libclc not detected"); the runs
  use the `libclc-22` of Ubuntu.

Every run is compared with its baseline with `--ignore-parameter normal_deriv_trunc_m`. The runs
are deterministic: on the integrated GPU, the three runs of each ICP on a frame set (see
[Speed of the two ICPs](#speed-of-the-two-icps)) wrote the same trajectory.

#### Accuracy and robustness

On fr1/xyz the OpenCL ICP passes all rules on both devices; on the integrated GPU:

```
$ tools/compare_benchmark.sh --rules xyz --ignore-parameter normal_deriv_trunc_m docs/benchmarks/baseline/fr1_xyz_icp build/benchmarks/fr1_xyz_opencl
rules xyz
baseline docs/benchmarks/baseline/fr1_xyz_icp (revision 879ee1c, tracker cpu, 757 frames)
candidate build/benchmarks/fr1_xyz_opencl (revision 06975d0, tracker opencl, 757 frames)
INFO parameter normal_deriv_trunc_m ignored: baseline 0.3, candidate (not recorded)
PASS failures: 0 tracking failures (baseline 0)
PASS ate: ATE RMSE 15.26 mm, limit 18.69 mm (baseline 15.69 mm)
PASS rpe1.translation: RPE (1 frame) translation RMSE 3.251 mm, limit 3.468 mm (baseline 3.153 mm)
PASS rpe1.rotation: RPE (1 frame) rotation RMSE 0.486 deg, limit 0.5234 deg (baseline 0.4759 deg)
PASS rpe1.translation.p99: RPE (1 frame) translation p99 8.495 mm, limit 9.318 mm (baseline 8.47 mm)
PASS rpe1.rotation.p99: RPE (1 frame) rotation p99 1.191 deg, limit 1.303 deg (baseline 1.184 deg)
PASS jumps: largest RPE (1 frame) of the tracked frames 10.69 mm, 1.785 deg, limit 50 mm, 5 deg
RESULT PASS
```

| Run | Tracking failures | ATE RMSE | RPE (1 frame) RMSE | RPE (1 frame) p99 | Largest RPE (1 frame) |
|-----|-------------------|----------|--------------------|-------------------|-----------------------|
| Baseline, CPU ICP | 0 | 15.69 mm | 3.153 mm, 0.4759° | 8.47 mm, 1.184° | 9.519 mm, 1.704° |
| CPU ICP, PoCL | 0 | 15.68 mm | 3.151 mm, 0.4758° | 8.46 mm, 1.185° | 9.516 mm, 1.704° |
| CPU ICP, integrated GPU | 0 | 15.70 mm | 3.152 mm, 0.4759° | 8.46 mm, 1.185° | 9.505 mm, 1.703° |
| OpenCL ICP, PoCL | 0 | 15.26 mm | 3.247 mm, 0.4860° | 8.479 mm, 1.191° | 10.70 mm, 1.785° |
| OpenCL ICP, integrated GPU | 0 | 15.26 mm | 3.251 mm, 0.4860° | 8.495 mm, 1.191° | 10.69 mm, 1.785° |
| Limit | 0 | 18.69 mm | 3.468 mm, 0.5234° | 9.318 mm, 1.303° | 50 mm, 5° |

The OpenCL ICP has a 2.8% smaller ATE than the CPU ICP and a 3.1% larger RPE (1 frame) RMSE in
translation, 2.1% in rotation. Its errors follow those of the CPU ICP frame by frame (the
correlation of the translation errors of the frames is 0.96): the largest RPE (1 frame),
10.69 mm, is that of frame 617, a blurred view of the desk top and the floor, where the CPU ICP
has 9.06 mm.

On fr1/desk the OpenCL ICP passes the prefix gate D1 and the time to loss D2 on both devices; on
the integrated GPU:

```
$ tools/compare_benchmark.sh --rules desk --ignore-parameter normal_deriv_trunc_m docs/benchmarks/baseline/fr1_desk_icp build/benchmarks/fr1_desk_opencl
rules desk
baseline docs/benchmarks/baseline/fr1_desk_icp (revision 879ee1c, tracker cpu, 551 frames)
candidate build/benchmarks/fr1_desk_opencl (revision 06975d0, tracker opencl, 551 frames)
INFO parameter normal_deriv_trunc_m ignored: baseline 0.3, candidate (not recorded)
PASS D1.failures: 0 tracking failures in frames 0-129 (baseline 0)
PASS D1.ate: ATE RMSE in frames 0-129 23.55 mm, limit 25.95 mm (baseline 22.95 mm)
PASS D1.rpe1.translation: RPE (1 frame) translation RMSE in frames 0-129 6.106 mm, limit 6.474 mm (baseline 5.885 mm)
PASS D1.rpe1.rotation: RPE (1 frame) rotation RMSE in frames 0-129 0.7947 deg, limit 0.8629 deg (baseline 0.7844 deg)
PASS D1.rpe1.translation.p99: RPE (1 frame) translation p99 in frames 0-129 15.53 mm, limit 18.32 mm (baseline 16.65 mm)
PASS D1.rpe1.rotation.p99: RPE (1 frame) rotation p99 in frames 0-129 2.061 deg, limit 2.293 deg (baseline 2.085 deg)
PASS D1.jumps: largest RPE (1 frame) of the tracked frames in frames 0-129 18.11 mm, 2.176 deg, limit 50 mm, 5 deg
PASS D2.loss: first loss event frame 156 (tracking failure), baseline frame 134 (jump of the tracked poses)
INFO D3 baseline: 141 tracking failures, ATE RMSE 686.6 mm, RPE (1 frame) RMSE 32.26 mm / 2.115 deg, mean coverage 0.8399 and mean absolute depth difference 281.7 mm of 410 fused frames
INFO D3 candidate: 395 tracking failures, ATE RMSE 862.3 mm, RPE (1 frame) RMSE 16.11 mm / 1.253 deg, mean coverage 0.836 and mean absolute depth difference 15.35 mm of 156 fused frames
RESULT PASS
```

| Run | D1: ATE RMSE | D1: RPE (1 frame) RMSE | D1: RPE (1 frame) p99 | D1: largest RPE (1 frame) | D2: first loss | D3: failures, fused frames |
|-----|--------------|------------------------|-----------------------|---------------------------|----------------|----------------------------|
| Baseline, CPU ICP | 22.95 mm | 5.885 mm, 0.7844° | 16.65 mm, 2.085° | 16.74 mm, 2.202° | 134 (jump) | 141, 410 |
| CPU ICP, PoCL | 22.94 mm | 5.881 mm, 0.7844° | 16.64 mm, 2.085° | 16.75 mm, 2.202° | 134 (jump) | 181, 370 |
| CPU ICP, integrated GPU | 22.93 mm | 5.902 mm, 0.7847° | 16.69 mm, 2.085° | 16.74 mm, 2.202° | 134 (jump) | 99, 452 |
| OpenCL ICP, PoCL | 23.53 mm | 6.100 mm, 0.7945° | 15.56 mm, 2.062° | 18.08 mm, 2.178° | 155 (failure) | 396, 155 |
| OpenCL ICP, integrated GPU | 23.55 mm | 6.106 mm, 0.7947° | 15.53 mm, 2.061° | 18.11 mm, 2.176° | 156 (failure) | 395, 156 |
| Limit | 25.95 mm | 6.474 mm, 0.8629° | 18.32 mm, 2.293° | 50 mm, 5° | not before 134 | reported |

No run has a tracking failure in frames 0 to 129. The OpenCL ICP keeps the camera about 20 frames
longer than the CPU ICP, and it loses it differently. The CPU ICP accepts the wrong motion to frame
134 (74 mm and 4.1° off on the integrated GPU) and goes on from the wrong pose; where it fails
later depends on small numerical differences (99 failures on the integrated GPU, 181 on PoCL, see
the toolchain results above). On the integrated GPU, the OpenCL ICP tracks frames 134 to 154
while the scene leaves the volume (the coverage of the ground truth run falls from 0.78 at frame
139 to 0.41 at frame 151), with RPE (1 frame) errors of up to 28.8 mm and 3.0°. Frame 155 is a
wrong fusion: the ICP returns Ok with a motion of 57.1 mm and 3.29°, where the ground truth moved
by 19.2 mm and 6.88°, an error of 39.2 mm and 4.52°, just below the 50 mm and 5° of a jump. It
finds 33 thousand inliers instead of the usual 140 thousand, and the fused frame raises the mean
absolute depth difference of the model agreement from 31 mm to 133 mm. From frame 156 on, it
reports every frame as a failure: Implausible in 115 frames, in which at most 30 thousand pixels
were associated with the model, and NotEnoughCorrespondences in 280. The pipeline holds the pose
and the model of frame 155, which the camera does not come back to, so no later frame is tracked
again. This is the documented behaviour of a tracking failure (see `Pipeline::processFrame`): the
pipeline has no relocalization. The model therefore stays consistent with the fused frames, with a
mean absolute depth difference of 15.35 mm over the 156 fused frames, against 281.7 mm over the
410 of the baseline, and the ATE of the whole run (D3) measures the held pose. D3 is reported, not
judged. On PoCL the OpenCL ICP rejects frame 155 as Implausible (15 thousand inliers) and holds the
pose of frame 154 from there on, with the same outcome: which of the two happens at the edge of
the basin of the ICP depends on the rounding of the device.

The ground truth runs (D4) pass on both devices; on PoCL, the device of the baselines:

```
$ tools/compare_benchmark.sh --rules groundtruth --ignore-parameter normal_deriv_trunc_m docs/benchmarks/baseline/fr1_xyz_groundtruth build/benchmarks/fr1_xyz_groundtruth
rules groundtruth
baseline docs/benchmarks/baseline/fr1_xyz_groundtruth (revision 879ee1c, tracker gt, 757 frames)
candidate build/benchmarks/fr1_xyz_groundtruth (revision 06975d0, tracker gt, 757 frames)
INFO parameter normal_deriv_trunc_m ignored: baseline 0.3, candidate (not recorded)
PASS tracking: 757 frames with model agreement in both runs
PASS agreement.coverage: largest coverage difference 1.26e-05 (frame 31), limit 0.001
PASS agreement.depth: largest difference of the mean absolute depth difference 0.0123 mm (frame 265), limit 0.5 mm
RESULT PASS

$ tools/compare_benchmark.sh --rules groundtruth --ignore-parameter normal_deriv_trunc_m docs/benchmarks/baseline/fr1_desk_groundtruth build/benchmarks/fr1_desk_groundtruth
rules groundtruth
baseline docs/benchmarks/baseline/fr1_desk_groundtruth (revision ae3c52f, tracker gt, 551 frames)
candidate build/benchmarks/fr1_desk_groundtruth (revision 06975d0, tracker gt, 551 frames)
INFO parameter normal_deriv_trunc_m ignored: baseline 0.3, candidate (not recorded)
PASS tracking: 551 frames with model agreement in both runs
PASS agreement.coverage: largest coverage difference 3.76e-05 (frame 249), limit 0.001
PASS agreement.depth: largest difference of the mean absolute depth difference 0.157 mm (frame 247), limit 0.5 mm
RESULT PASS
```

As in the toolchain results above, the largest differences of fr1/desk lie where the scene has
left the volume, in frames 235 to 253 with a coverage of 0.12 to 0.18; in frames 0 to 149 they are
at most 0.011 mm and 1.3e-5. On the integrated GPU, whose arithmetic differs from that of PoCL, the
largest differences are 1.68e-5 in the coverage and 0.0121 mm in the mean absolute depth
difference on fr1/xyz, and 1.17e-4 and 0.45 mm (frame 243, 90% of the limit) on fr1/desk, again in
the frames outside the volume (239 to 246, coverage 0.11 to 0.15); in frames 0 to 149 of fr1/desk
they are at most 0.0093 mm and 1.3e-5.

#### Speed of the two ICPs

The two ICPs were measured in one session on the integrated GPU, in three pairs of runs of each
frame set whose order alternated (opencl, cpu; cpu, opencl; opencl, cpu), in wall clock time (the
queue of the program does not profile). The tracking time of a frame is `tracking_ms`: `icp_ms`
for the CPU ICP, which includes the conversion of the depth image and `cv::cvtColor`, and the sum
of `preprocessing_ms`, `icp_ms` and `model_pyramid_ms` for the OpenCL ICP. On fr1/desk the frames
10 to 155 are evaluated, which both ICPs track. Medians and p95 over the frames of the three runs:

| Frame set | Tracker | Tracking | ICP | Preprocessing | Model pyramid | Frame |
|-----------|---------|----------|-----|---------------|---------------|-------|
| fr1/xyz | OpenCL ICP | 36.18 / 98.31 ms | 23.81 / 76.21 ms | 8.18 / 19.92 ms | 2.46 / 7.49 ms | 117.93 / 363.24 ms |
| fr1/xyz | CPU ICP | 128.69 / 201.26 ms | 128.69 / 201.26 ms | (7.47 / 23.41 ms) | (2.41 / 7.82 ms) | 223.18 / 460.55 ms |
| fr1/desk | OpenCL ICP | 35.75 / 124.36 ms | 24.51 / 104.38 ms | 7.53 / 20.77 ms | 2.27 / 5.82 ms | 115.30 / 258.98 ms |
| fr1/desk | CPU ICP | 131.19 / 185.07 ms | 131.19 / 185.07 ms | (8.65 / 21.89 ms) | (2.26 / 6.76 ms) | 248.20 / 607.25 ms |

The pipeline also runs the preprocessing and the model pyramid with the CPU ICP (in parentheses);
they are not part of its tracking time. In each pair the OpenCL ICP was faster: its median tracking
time per run was 28.3 to 47.9 ms on fr1/xyz and 30.3 to 48.7 ms on fr1/desk, that of the CPU ICP
89.5 to 165.1 ms and 85.7 to 149.9 ms. The load average (1 minute) of the machine, which ran other
work, was 11 to 27 during the session, and every stage took 1.3 to 4.7 times as long as in an earlier
session at a load of 2.7 to 10 (the calm session), with the same kernels and ICP: there the OpenCL
tracking took 10.2 ms in the median on fr1/xyz (ICP 5.1 ms, preprocessing 3.8 ms), the CPU ICP
36.9 ms, and a frame 47.1 ms with the OpenCL ICP.

* Gated, passed: the OpenCL tracking on the integrated GPU is faster than the CPU ICP on this
  machine, in every pair, by a factor of 3.6 in the median on fr1/xyz.
* Target, met only without load: the median ICP time on the integrated GPU for 640x480 frames was
  23.8 ms in this session, above the target of 10 ms, and 5.1 ms in the calm session. The time of an
  ICP iteration grows with the load of the host more than that of the other stages (see the round
  trips below). Of the frame time of 118 ms, the raycast took 21.3 ms and the ICP 23.8 ms.
* PoCL, reported: in the gate runs on PoCL, which ran one after the other under a load of 11 to 40
  from other work, the OpenCL tracking took 574 ms per frame of fr1/xyz in the median (preprocessing
  455 ms, ICP 99 ms, model pyramid 7.4 ms) and the CPU ICP 132 ms. On a CPU device with 2 threads,
  the OpenCL tracking is slower than the CPU ICP; the frame took 3.1 s with the OpenCL ICP, 2.2 s of
  it the raycast.

#### Decisions on real data

The design left some choices of the OpenCL ICP to measurements on fr1/xyz and fr1/desk. The
measurements below used the integrated GPU; the runs with other settings than those of the
repository used a build of an earlier version of the commit "Record the OpenCL tracking in the
benchmarks" that read the setting from the environment and logged the update of every
Gauss-Newton iteration (not part of the repository).

* Early exit of a pyramid level. A level ended once an update was below 1e-6 rad and 1e-6 m. On
  the real frames the updates do not vanish, because the correspondences change between
  iterations: 242 of the 756 tracked frames of fr1/xyz ran all 10 iterations of level 0, whose
  tenth update still moved the scene by up to 0.22 mm (median 6 µm). This revision ends a level
  once the update moves the scene by less than 1e-5 m, measured as |S x| = |(L ω, τ)| at the mean
  inlier depth L (`IcpSettings::minUpdate`):

  | Exit of a level, iterations | fr1/xyz: ATE RMSE | RPE (1 frame) RMSE | Level-0 iterations, frames at the limit | fr1/desk: D1 ATE RMSE, first loss |
  |-----------------------------|-------------------|--------------------|-----------------------------------------|-----------------------------------|
  | 1e-6 rad and 1e-6 m, 10/5/4 (before) | 15.260 mm | 3.247 mm, 0.4859° | 6.80, 242 | 23.54 mm, 156 |
  | never, 10/5/4 | 15.256 mm | 3.248 mm, 0.4861° | 10, 756 | 23.54 mm, 156 |
  | \|S x\| < 1e-5 m, 10/5/4 (this revision) | 15.261 mm | 3.251 mm, 0.4860° | 4.44, 51 | 23.55 mm, 156 |
  | \|S x\| < 3e-5 m, 10/5/4 | 15.260 mm | 3.247 mm, 0.4862° | 3.43, 17 | 23.54 mm, 156 |
  | \|S x\| < 1e-4 m, 10/5/4 | 15.264 mm | 3.249 mm, 0.4861° | 2.60, 2 | 23.53 mm, 156 |
  | 1e-6 rad and 1e-6 m, 20/10/8 | 15.266 mm | 3.249 mm, 0.4860° | 9.07, 166 | 23.54 mm, 156 |

  No setting changes the tracking measurably, but the iterations cost time: in two interleaved
  pairs of runs of fr1/xyz the median ICP time fell from 6.9 to 5.9 ms and from 8.2 to 5.5 ms
  with 1e-5 m. Larger thresholds save more iterations. 1e-5 m is an order of magnitude below the
  largest errors that the three recovery tests of the ICP measure on the synthetic scenes (0.07 to
  0.22 mm), and these measurements do not change with it. Twice the iterations on every level do
  not help either, so the iterations stay 10, 5 and 4. Level 2 still runs its 4 iterations in 708 of
  the 756 frames of fr1/xyz: its updates do not get below 1e-5 m within them (median 50 µm in the
  fourth), and levels 1 and 0 finish the alignment.
* Host round trips or a solve on the device. Every Gauss-Newton iteration reads the sums of the
  reduction back and solves on the host. An iteration, with the reduction kernel, the read-back and
  the solve, took 0.41 ms in the median and 2.66 ms in the p95 on the integrated GPU in the calm
  session (`icp_ms` per iteration over the frames of fr1/xyz), and 1.92 ms and 6.18 ms in the gate
  session above, under a load of 11 to 27. With 12.3 iterations per frame the
  ICP took 5.1 ms in the median in the calm session, below the target of 10 ms, so a solve on the
  device is not needed for the target there. The ICP suffers most from the load of the host, though:
  the frames at or above the p95 of the ICP time run as many iterations as the others (12.4 against
  12.3 in the calm session), and their preprocessing is slow as well (12.9 ms against 3.8 ms in the
  median), so the tail is the latency of the host, which every iteration meets at its blocking read,
  about 13 times per frame. By the ratio of kernel time to wall time of the synthetic benchmark
  (`benchmark.tracking`), roughly half of the median ICP time is round trips even without load. A
  solve of the coarse levels on the device, or one read-back per level, is left to a later change,
  with the host solver as the test oracle. That change solves all levels on the device, see
  [2026-12-23](#2026-12-23-solve-of-the-icp-on-the-device-commit-ab8e842).
* The vertices of the current frame recomputed from the depth inside the ICP kernel. Measured
  on the ICP before its integration, it saves 0.4 to 0.8 ms of kernel time with the same results,
  at most 2% of the frame time of 47 ms of the calm session, at the price of another interface of
  `Icp`. Not done.
* A cheaper bilateral filter. The preprocessing of the current frame, with the 13x13 bilateral
  filter, took 3.8 ms of the 47 ms of a frame in the calm session. It does not dominate the
  frame; not done.
* The degeneracy threshold τ = 1e-4. The smallest ratio of the eigenvalues of the scaled normal
  equations is 0.00177 to 0.0326 on fr1/xyz and 0.0038 to 0.0284 in the tracked frames of
  fr1/desk, at least 18 times τ: all 6 directions are updated in every frame. The smallest
  ratios belong to views dominated by planes, like frames 614 to 621 of fr1/xyz (desk top and
  floor, ratios 0.0018 to 0.0021). Their errors are those of the CPU ICP, which has no such
  threshold (frame 617: 10.69 mm and 9.06 mm), and over the quarter of the frames of fr1/xyz with
  the smallest ratios (below 0.0061) the RPE (1 frame) RMSE is 3.29 mm and 0.526° for the OpenCL
  ICP and 3.16 mm and 0.517° for the CPU ICP, about the same ratio of the errors as over all
  frames. There is no sign of drift along weakly constrained directions; τ stays.
* Constant velocity. `Settings::constantVelocity` (off) starts the tracking from the motion of
  the frame before. On fr1/xyz it changes nothing (ATE RMSE 15.263 mm); on fr1/desk the first
  loss moves from frame 156 to 163, but as a jump: the guess carries the ICP into a wrong
  alignment that passes the plausibility checks. It stays a setting of the library without an
  option of the program.
* Motions outside the basin of the guess. On the synthetic scene of the tests, sideways motions of
  12 to 18 cm from the guess are reported Ok with the pose of the guess, which the plausibility
  checks cannot see. The camera of the frame sets moves by at most 32 mm and 2.7° (fr1/xyz) and
  45 mm and 6.9° (fr1/desk) from one frame to the next. Measured as a displacement of the scene, the
  rotations matter as well: a rotation of 6.9° moves the scene by about 12 cm at 1 m, the range of
  the synthetic false Ok. That happened on fr1/desk: frame 155, the largest rotation of either set
  (6.88°), was returned Ok and fused on the integrated GPU with an error of 39.2 mm and 4.52° (see
  above), a wrong local minimum that trades rotation for translation, while PoCL rejected it. No
  check was added, because none of the recorded statistics separates that frame from the frames 133
  to 154 before it, which were tracked: its rmse (10.1 mm) and smallest eigenvalue ratio (0.0077)
  lie within theirs (6.6 to 13.5 mm, 0.0049 to 0.028), and its 32684 inliers, the fewest of the run,
  are 16% below those of frame 152; its inlier ratio, 0.16 of 203801 valid points, is the lowest of
  the run as well, against 0.196 for frame 152 and the limit of 0.1. A threshold between the two
  would be fitted to one frame. The [measurements of 2026-12-23][placement] compare further checks
  on both frame sets and on synthetic motions.

[placement]: #2026-12-23-placement-after-sparse-frames-and-plausibility-of-the-tracked-poses

### 2026-12-22: Removal of the CPU ICP, commit c15b3c3

The removal of the CPU ICP, of `--tracker cpu` and `--use-icp` and of the code that existed only for
them must not change an output of the OpenCL ICP or of the ground truth mode. These runs therefore
compare the program with the one before the removal, built in the same image, in addition to judging
it against the [baselines](#baselines). The program before the removal is commit
b8469849d9edf5e5eff2f62163079ef7e10ea85f (the tag `last-cpu-icp`, which its outputs name in
`revision`); the program after it is commit c15b3c3e367422d9c11c98e1581593209729790b, the last one
before the commit that adds this section and changes only `docs/`. Both were built from clean
exports with the `release` preset (the `clang-release` and `asan-ubsan` presets on PoCL as well) in
the images of `ci/Dockerfile`, limited to 2 CPUs, on the machine of the baselines, on two OpenCL
devices: PoCL 6.0 with LLVM 18.1.8, and the integrated GPU, AMD Radeon Graphics (renoir) with Mesa
26.2.4 (rusticl, radeonsi) and Linux 7.0.0, selected as in the section above. On the integrated GPU
both programs ran in one session; the outputs of the program before the removal on PoCL are of
2026-12-19. The integrated GPU also drives the display of the machine, which ran other work: the
load average (1 minute) at the start of the benchmark runs below was 7.0 to 18.0.

#### Identity with the program before the removal

* PoCL, `release`, `clang-release` and `asan-ubsan` presets: 25 end-to-end, benchmark and golden
  tests (`e2e.*`, `benchmark.*`, `golden.*`) exist in both programs. Two of them cannot be compared:
  `benchmark.tracking` prints only timings, and `golden.detects_differences` was rewritten. Of the
  other 23, 22 print the same output, but for timings, dates, the host and the paths of the build,
  and `e2e.help` differs as intended: the help text no longer offers `cpu` and `--use-icp`. The
  files that the tests leave in the directories `e2e_*` and `benchmark_synthetic_*` are the same
  (`model_agreement.txt`, the trajectories, `frames.csv` without its timing columns, the summaries
  without date, host and timings, bit for bit; the copy of the program that
  `e2e.relocated_executable` starts is not compared). The tests of the CPU ICP (`e2e.icp`,
  `e2e.icp_depth_scale`, `e2e.icp_tracking_failure`, `e2e.resized_frame_fails_tracker_cpu`,
  `benchmark.synthetic`) are gone with it. `benchmark.synthetic_groundtruth` is new; its files equal
  those of the same run of the program before the removal.
* The integrated GPU: `-L e2e` of the program before the removal and `-L 'opencl|e2e'` of the
  program after it pass (28 of 28 and 132 of 132, test timeout 120 s). They have 22 of the 23
  compared tests (all but `benchmark.compare`, which has neither label), and the result is the same:
  21 are identical, `e2e.help` differs as intended.
* fr1/xyz and fr1/desk on the integrated GPU, `tools/benchmark.sh --tracker opencl|gt`: three runs
  of each program per frame set and tracker, interleaved, give the same trajectory (all six are one
  file), and the columns of `frames.csv` without timings (`tracked`, `coverage`,
  `mean_abs_depth_diff_m` and the ICP statistics) and the summary without date, revision, host and
  timings of every pair are identical:

  | Frame set | Tracker | `trajectory.txt` md5 |
  |-----------|---------|----------------------|
  | fr1/xyz | opencl | `896895c5124f01a47750d23186a0a0d2` |
  | fr1/xyz | gt | `954bf774d61b14a27609b704bfdcfac5` |
  | fr1/desk | opencl | `62e4ac05353849480a5dd3a1aa732a04` |
  | fr1/desk | gt | `c59adf322b84d26777c151391e350eb7` |

* No kernel, golden output or baseline differs between the two programs:

  ```
  $ git diff b8469849d9edf5e5eff2f62163079ef7e10ea85f c15b3c3e367422d9c11c98e1581593209729790b -- \
        src/kinfu/kernels tests/golden/opencl tests/golden/opencl_tracking_failure \
        tests/golden/groundtruth tests/golden/synthetic_tum docs/benchmarks/baseline
  ```

  prints nothing.

#### Accuracy and robustness

`tools/compare_benchmark.sh` with `--ignore-parameter normal_deriv_trunc_m` judges the runs of the
integrated GPU against the baselines of the CPU ICP (the OpenCL runs, with `--rules xyz` and
`--rules desk`) and of the ground truth (the ground truth runs, with `--rules groundtruth`). Every
rule of both frame sets passes in all three rounds, with the numbers of the OpenCL ICP in the
section of 2026-12-18 above: on fr1/xyz an ATE RMSE of 15.26 mm (limit 18.69 mm), an RPE (1 frame)
RMSE of 3.251 mm and 0.486 deg (limits 3.468 mm and 0.5234 deg) and no tracking failure; on fr1/desk
an ATE RMSE of 23.55 mm in frames 0 to 129 (limit 25.95 mm) and the first loss at frame 156 (not
before 134).

In the ground truth runs the model agreement differs from the baselines by at most 1.68e-05 in
coverage (frame 452) and 0.0121 mm in the mean absolute depth difference (frame 265) on fr1/xyz, and
by 0.000117 (frame 258) and 0.45 mm (frame 243, against the limit of 0.5 mm) on fr1/desk. These are
the differences of the integrated GPU to the baselines, which were recorded on PoCL; the ground
truth runs of the program before the removal have the same trajectories and `frames.csv` columns,
so they differ in the same way.

#### Speed

The speed is reported, not gated: no CPU ICP is left to compare with, and no stage of the
pipeline changed. What the program does differently is the model agreement and the viewer: they
download the metric depth that the pipeline already has (1.2 MB of a fused frame at 640x480)
instead of converting the depth image again on the host. The model agreement is printed inside the
timed frame (`Frame time`). The three pairs of runs above alternated the order of the two programs
(the program before the removal first in pairs 1 and 3, the program after it first in pair 2).
Median of `frame_ms` in `frames.csv` over the frames 10 to the last (fr1/desk: 10 to 155, which the
OpenCL ICP tracks) of each run, before / after the removal, in ms:

| Frame set | Tracker | Pair 1 | Pair 2 | Pair 3 | Ratios (after / before) |
|-----------|---------|--------|--------|--------|-------------------------|
| fr1/xyz | opencl | 147.7 / 107.6 | 64.5 / 81.8 | 118.9 / 117.2 | 0.73, 1.27, 0.99 |
| fr1/xyz | gt | 64.2 / 64.7 | 53.5 / 48.7 | 80.1 / 81.5 | 1.01, 0.91, 1.02 |
| fr1/desk | opencl | 85.9 / 99.2 | 124.8 / 128.0 | 118.6 / 115.6 | 1.15, 1.03, 0.97 |
| fr1/desk | gt | 75.4 / 79.2 | 65.1 / 60.4 | 87.4 / 93.4 | 1.05, 0.93, 1.07 |

The median tracking time of the OpenCL runs over the same frames (`tracking_ms`, the sum of the
preprocessing, the ICP and the model pyramid) was 74.0 / 57.4, 15.4 / 22.2 and 61.3 / 61.7 ms on
fr1/xyz and 31.6 / 42.2, 67.0 / 65.3 and 40.6 / 39.7 ms on fr1/desk.

The load of the machine decides these numbers, not the program: the median frame time of the
program before the removal on fr1/xyz with the OpenCL ICP ranged from 64.5 to 147.7 ms, and the
ratios of a pair lie on both sides of 1 in every row. The runs show no change of speed, and they are
too noisy to exclude a small one.

### 2026-12-23: Frames with a given pose and interpolation of the raycast, commit 25ae870

Four commits make the frames with a given pose and the raycast of every frame faster and must not
change an output: the pyramid of the model is computed for tracked frames only, the pyramid of a
frame only if it is read, and the interpolation of the volume no longer branches on its corners (the
fourth commit adds the test of the interpolation). These runs compare the program with the one
before them, commit a8c2fddd0300c17022d436a254f80645a1d512d3. The program after them is commit
25ae870f3fb6b42d824bfd8e1a8274f61b7bb727, the last one before the commit that adds this section and
changes only `docs/`. The build, the devices and the software are those of the section above. The
machine ran other work: the load average (1 minute) at the start of the runs of `tools/benchmark.sh`
was 24 to 55.

#### Identity

* PoCL, `release` preset, and the integrated GPU: the 25 and 24 end-to-end, benchmark and golden
  tests that both programs have print the same output, but for timings, dates, the host and the
  paths of the build, and leave the same files, compared as in the section above. The suite passes
  after every one of the four commits on PoCL (211 of 211 at the end), and `-L 'opencl|e2e'` passes
  on the integrated GPU (135 of 135, test timeout 120 s).
* fr1/xyz and fr1/desk on the integrated GPU, `tools/benchmark.sh --tracker opencl|gt`, three
  interleaved pairs of runs per frame set and tracker: every `trajectory.txt` has the md5 of the
  table in the section above, and the columns of `frames.csv` without timings are the same in every
  pair. `tools/compare_benchmark.sh` passes every rule for all twelve runs of the new program, with
  the numbers of the section above.

The bit identity holds for these two devices. The sums of the interpolation are the same in the same
order, but OpenCL C leaves it to the compiler where it contracts a product and a sum.

#### Speed

Median over the frames 10 to the last (fr1/desk: 10 to 155, which the OpenCL ICP tracks) of each
run, before / after, in ms. The program before ran first in pairs 1 and 3, the program after it
first in pair 2.

| Frame set | Tracker | Pair | Frame | Ratio | Raycast | Ratio | Preprocessing |
|-----------|---------|------|-------|-------|---------|-------|---------------|
| fr1/xyz | gt | 1 | 86.4 / 68.2 | 0.79 | 26.9 / 14.9 | 0.55 | 10.8 / 3.2 |
| fr1/xyz | gt | 2 | 84.6 / 59.6 | 0.70 | 23.0 / 13.2 | 0.58 | 9.3 / 3.9 |
| fr1/xyz | gt | 3 | 83.8 / 64.5 | 0.77 | 24.9 / 13.7 | 0.55 | 8.2 / 3.4 |
| fr1/xyz | opencl | 1 | 155.8 / 134.7 | 0.86 | 27.0 / 15.0 | 0.55 | 10.6 / 9.7 |
| fr1/xyz | opencl | 2 | 94.5 / 87.6 | 0.93 | 19.3 / 12.1 | 0.63 | 7.9 / 7.8 |
| fr1/xyz | opencl | 3 | 91.1 / 82.3 | 0.90 | 18.6 / 11.0 | 0.59 | 7.4 / 7.5 |
| fr1/desk | gt | 1 | 93.6 / 61.8 | 0.66 | 33.0 / 13.4 | 0.41 | 14.8 / 3.2 |
| fr1/desk | gt | 2 | 94.3 / 68.3 | 0.72 | 23.7 / 12.8 | 0.54 | 10.7 / 3.4 |
| fr1/desk | gt | 3 | 84.9 / 57.3 | 0.67 | 27.7 / 12.6 | 0.46 | 7.6 / 2.9 |
| fr1/desk | opencl | 1 | 179.4 / 152.7 | 0.85 | 33.2 / 16.8 | 0.51 | 11.7 / 10.9 |
| fr1/desk | opencl | 2 | 131.5 / 126.3 | 0.96 | 21.1 / 11.8 | 0.56 | 10.9 / 10.4 |
| fr1/desk | opencl | 3 | 102.1 / 90.2 | 0.88 | 27.0 / 14.3 | 0.53 | 7.1 / 7.7 |

A frame with a given pose takes 0.66 to 0.79 of the time, a tracked one 0.85 to 0.96. The raycast
takes 0.41 to 0.63 of the time, 0.55 in the median of the twelve pairs. The preprocessing of a frame
with a given pose is the conversion of the images only, without the filter and the pyramid.

#### Kernel of the raycast

The raycast was the longest stage of a frame with a given pose, and took about as long as the ICP of
a tracked one. These measurements looked for a faster work-group size and for the reasons behind its
time. A tool that is not part of the repository raycasts the volume of every frame of a ground truth
run with every kernel, in an order that changes from frame to frame, and times each one like the
program does. The load average was 14 to 31. Every kernel below wrote the same vertex, normal, depth
and color maps as the kernel before the change, bit for bit, in every 20th frame of both sequences
on the integrated GPU and in the first 5 frames of both on PoCL (the kernel before the change in
other work-groups: the first 4 of fr1/xyz). Medians over the frames from 10 on:

* Work-group size. No size is 10% faster than 16 x 8 on both frame sets, which was the condition
  for a change, neither before nor after it. Median raycast time over the frames from 10 on,
  relative to that of the same kernel in work-groups of 16 x 8:

  | Kernel | Frame set | 8 x 8 | 32 x 4 | 64 x 1 |
  |--------|-----------|-------|--------|--------|
  | before | fr1/xyz | 1.02 | 1.06 | 1.30 |
  | before | fr1/desk | 0.92 | 1.08 | 1.21 |
  | after | fr1/xyz | 0.99 | 1.02 | 1.10 |
  | after | fr1/desk | 0.96 | 1.09 | 1.30 |

  The rays of a work-group are too similar for its shape to matter: in the median frame of fr1/xyz a
ray takes 116 steps on average and the longest ray of a wavefront (64 work-items) 119.
* The branches of the interpolation. A sample of the TSDF reads eight voxels, and a branch for each
  of them made every load wait for the one before it. Without the branches the raycast takes 0.70 of
  the time on fr1/xyz and 0.63 on fr1/desk if the voxels are loaded one by one. If they are loaded
  in pairs along x, which is what the program does, it takes 0.52 and 0.39 in the same session. On
  PoCL the pairs take about two thirds of the time of the kernel before the change.
* Ideas measured on top of the new kernel and not adopted. Evaluating the hit after the march
  instead of inside it changes nothing (1.00 on both frame sets): the rays of a wavefront hit in 2.6
  different steps on average (fr1/xyz). Reading two samples of a ray at once is slower (1.16 and
  1.15). Skipping the samples in bricks of 8 x 8 x 8 cells without a positive corner, where no
  surface can end, takes 7.7 and 7.0 ms for the rays, but finding these bricks reads the 64 MB of
  the TSDF in every frame, 3.5 and 3.7 ms, so the sum is not faster (1.02 and 1.10). On PoCL, where
  the memory is not the limit, it would take 0.37 of the time of the new kernel.

### 2026-12-23: Placement after sparse frames and plausibility of the tracked poses

The ICP can reject every complete frame after a sparse start. It can also report a wrong pose as
`Ok`, as on frame 155 of fr1/desk on the integrated GPU and for sideways motions of 12 to 18 cm in
the synthetic scene (see [Decisions on real data](#decisions-on-real-data)). The first problem
concerns when the pipeline commits to a placement. The second concerns which motions it accepts.

At level 0, a *valid point* of the current frame has both a vertex and a normal. The *overlap*
counts valid points that project onto a model pixel with both a vertex and a normal. A point in
the overlap is *near* if the distance between the two points in the model camera frame is at most
0.10 m (`IcpSettings::maxDistance`). Of the remaining points, those at greater depth than the model
point are *behind* the model, the others in front. A near point is an *inlier* if the normals
differ by at most 20°. The library reports valid points and inliers at the last reduction, before
the final update. Only the measurement program counts overlap, near and behind and forms the ratios
inliers / overlap, near / overlap and behind / inliers.

The program is separate from the repository. It calls the library components in pipeline order,
with extra counters in the reduction. On the integrated GPU its two runs at camera speed from
frame 0 reproduce the trajectories of `kinect_fusion` bit for bit. The other runs vary the motion,
the model or the checks.

* **30 tracked runs**, on the integrated GPU. The model grows with the accepted poses. The runs use
  fr1/xyz at camera speed and with every 2nd, 3rd, 4th, 5th, 6th or 8th frame at various offsets,
  and fr1/desk from frames 0, 60, 160, 200, 240, 280, 320, 360, 400, 440 and 480. Further runs take
  every 2nd, 3rd or 4th frame of fr1/desk starting at frame 0 or 280. Skipping frames increases the
  motion between measurements.
* **Ground truth model**, on the integrated GPU. The program fuses at the ground truth poses.
  At every 2nd frame of fr1/desk and every 4th of fr1/xyz it tracks frames 1, 2, 3, 4, 6, 8, 12
  and 16 steps ahead against the prediction at that pose, starting from no motion. Errors in the
  ground truth blur the model.
* **Synthetic motions**, on PoCL. The camera translates 1 to 30 cm in five directions or rotates
  1 to 30° about three axes in the two scenes of the tests and three scenes of random spheres.
  The images have the noise of the sensor model, at 160 × 120 and 640 × 480 pixels, for 2400
  motions in all.

The motion error is the mean distance between the positions of the same scene points transformed
by the estimated and the true motion, relative to the camera of the model prediction. The program
samples valid depths every 16 pixels along both axes. The displacement of a motion is the same
mean distance compared with no motion. The ground truth of fr1/desk itself can be about 55 mm
off from one frame to the next. On real data a motion counts as *right* below 40 mm error and
*wrong* above 80 mm, on synthetic data below 15 mm and above 30 mm. The counts omit motions in
between.

#### Sparse frames at the start

With confirmation on the first successful tracking, two frames with depths in a window of 4 or
8% of the image can track each other and fix the placement for the rest of the sequence. In the
synthetic runs, only 1.2 to 7% of the valid points of subsequent complete frames are inliers.
The ICP requires 10%. Each failure leaves the model too small for the next frame, even where
98 to 100% of the overlap consists of inliers.

An alternative required inliers for 40% of the overlap instead of 10% of the valid points.
On an almost plane patch, motion along the surface hardly changes that fraction. A separate
experiment on PoCL used 320 × 240 images with sensor noise, a centred or off-centre 4% window
in the first one or two frames, and one, two or four trajectory steps to the first complete frame.
There were 36 sequences across the default scene and two scenes of random spheres. Here the
displacements are measured on a grid at 1 m depth, spaced 0.1 m from −0.4 to 0.4 m horizontally
and −0.3 to 0.3 m vertically. In 18 of the 24 sequences with random spheres the ICP constrained
only five directions and fused the first complete frame as `Ok` with these errors.

| Steps | True displacement | Motion error of the first complete frame |
|-------|-------------------|------------------------------------------|
| 1 | 24 mm | 26 to 30 mm |
| 2 | 49 mm | 55 to 60 mm |
| 4 | 97 mm | 109 to 117 mm |

Even a single sparse frame can thus spoil the first complete fusion where a restart would have
been possible. In two other sequences with two sparse frames, every subsequent frame still failed
with `NotEnoughCorrespondences`. The overlap rule was rejected.

The pipeline keeps the ICP check on valid points. For each placement it remembers the largest
level-0 inlier count of a successfully tracked frame, initially zero. With the default
`minInlierRatio` of 0.1, a tracked frame confirms the placement once that count reaches 10% of
**all pixels**. No frame can need more inliers for the ratio check. A given pose confirms the
placement immediately. A confirmed placement stays for the rest of the sequence.

A failure discards a provisional placement if the frame has enough valid depths to place the
volume (at least 64 and at least 1% of the pixels by default) and either no tracking has succeeded
in it or the largest count is below 10% of the failing frame's **valid depths**. These are depths
in range, even where a normal cannot be computed. The failed frame is never fused. After a discard
the next frame with enough depths or a given pose starts a new volume.

There are two limits. If the count only just confirms the placement, camera motion can still take
enough of the model out of view to make every later complete frame untrackable. A small object may
keep the placement provisional throughout a scan. Failures with similarly few depths can leave
the volume intact, but a single failed complete frame can discard the whole scan.

**Synthetic sequences.** The program before this change recovers in 21 of the 36 sequences and
rejects every complete frame of the other 15, all of them with two sparse frames. With the rule all
36 recover. The first complete frame fails and discards the placement, or a sparse frame did so
before it, and the next complete frame places the volume. Every frame after that is fused, with a
motion error of at most 3 mm.

**Real sequences.** On the integrated GPU, 18 sequences of 60 frames start at frame 0 of fr1/xyz and
at the frames 0 and 60 of fr1/desk. In the first one or two frames only a square window has depths,
with 4% of the pixels in the centre of the image or to its side, or with 8% in its centre. The
comparison is with the library of commit a8c2fdd. The commits between it and this change do not
change a pose.

| First frames with depths in a window | Sequences | Fused frames before | Fused frames after | First complete frame fused after |
|--------------------------------------|-----------|---------------------|--------------------|----------------------------------|
| one, any window | 9 | 59 of 60 | 59 of 60 | the second |
| two, 4% to the side | 3 | 59 of 60 | 59 of 60 | the first |
| two, 4% or 8% in the centre | 6 | 2 of 60 | 59 of 60 | the second |

In the last row the second frame is tracked with 3689 to 11807 inliers. The next one, the first
complete frame, finds 4551 to 13408 inliers for 212916 to 246190 valid points, at most 5.4%, and
fails. Before, the other 57 frames failed as well. Now that failure discards the placement and the
next frame places the volume. The largest motion error from one fused frame to the next is 8.3 mm on
fr1/xyz, 11.1 mm on fr1/desk from frame 0 and 16.3 mm from frame 60. The sequences that recovered
before have the same largest errors within 0.1 mm.

**Small object.** A test tracks an object in a window of 64 × 64 of 320 × 240 pixels, which keeps
the placement provisional. A failing frame with the same window changes neither the volume nor the
pose, and the next frame is fused into the same volume.

**Complete frames.** Frame 1 confirms the placement on both frame sets, with 106166 inliers on
fr1/xyz and 155863 on fr1/desk against the 30720 that are 10% of all pixels. The trajectories of
the full runs on the integrated GPU, with the trackers `opencl` and `gt`, are those of the program
before the change bit for bit.

#### Wrong poses that are reported Ok

The measurements below concern the candidate checks, independently of the placement change.
The program also recomputes the correspondences at the returned pose. The table gives the
smallest inliers / overlap and near / overlap and the largest behind / inliers for right motions.
Parentheses give the value or range for wrong motions. The tracked runs count accepted motions.
The synthetic comparisons include solutions within the motion limits (0.15 m translation and
15° rotation) so the candidate ratios can be judged before applying a ratio check. The last row
separates rotations about the optical axis from the other motions in the two scenes of the tests.

| Runs | Right, wrong | Inliers / overlap | Near / overlap | Behind / inliers |
|------|--------------|-------------------|----------------|------------------|
| fr1/xyz, every 1st to 3rd frame | 1386, 0 | 0.69 | 0.95 | 0.027 |
| fr1/xyz, every 4th to 8th frame | 1146, 56 | 0.42 (0.42 to 0.87) | 0.62 (0.57 to 0.98) | 0.39 (0.001 to 0.40) |
| fr1/desk from frame 0 | 147, 1 | 0.49 (0.42) | 0.92 (0.85) | 0.077 (0.18) |
| fr1/desk from ten later frames | 2542, 2 | 0.49 (0.60, 0.73) | 0.85 (0.97, 0.98) | 0.096 (0.012, 0.035) |
| fr1/desk, every 2nd to 4th frame | 171, 5 | 0.56 (0.41 to 0.65) | 0.87 (0.76 to 0.98) | 0.047 (0.002 to 0.30) |
| Synthetic, scenes of the tests | 282, 158 | 0.44 (0.23 to 0.69) | 1.00 (0.62 to 0.90) | 0.001 (0.058 to 0.56) |
| Synthetic, random spheres | 540, 390 | 0.99 (0.35 to 0.86) | 0.99 (0.40 to 0.96) | 0.012 (0.021 to 0.82) |
| Synthetic, scenes of the tests, about the optical axis | 8, 105 | 0.53 (0.51 to 1.00) | 1.00 (0.97 to 1.00) | 0.000 (0.000 to 0.023) |

The wrong motion in the third row is frame 155. Its root mean squared point-to-plane residual
over the inliers is 10.1 mm (right motions on fr1/desk reach 20.1 mm). The ratio of the smallest
to the largest eigenvalue of the scaled normal equations is 0.0077 (right motions range from
0.0005 to 0.024). Comparing the estimated motion with the preceding motion gives a mean distance
of 49 mm between the transformed scene points (right motions reach 242 mm).

**Inliers / overlap.** A minimum of 0.45 would reject frame 155 (0.416), but fits the gap to
frame 134 (0.494). Right motions reach down to 0.420 on fr1/xyz with every fifth frame and 0.44
in the synthetic scenes of the tests. Even 0.40 rejects two right motions that pass the library
check against the ground truth model of fr1/desk. Tracking frame 138 from frame 134 gives 0.393
with 32 mm error, and from frame 136 gives 0.399 with 38 mm error. Conversely, 47 motions on
that model pass the 0.40 check and fail the library check, including 16 wrong ones with errors
of 80 to 144 mm. The overlap check also rejects 47 previously accepted wrong motions, taking the
total accepted wrong motions from 139 to 108. It rejects 44 previously accepted synthetic motions
and 14 previously accepted motions against the ground truth model of fr1/xyz, all wrong.

**Near / overlap.** Requiring at least 0.88 rejects frame 155. Over the synthetic motions
(excluding rotations about the optical axis in the two scenes of the tests) and fr1/xyz against
the ground truth model, it rejects all but 7 of 612 wrong motions and none of 2015 right ones.
On fr1/desk against the ground truth model it rejects 21% of the right motions after frame 130.
The tracked run from frame 160 covers all 390 frames without a wrong motion. Adding the check
rejects frame 174 and every frame tried after it.

**Behind / inliers.** The proposed maximum of 0.12 is a quarter above the largest ratio for a
right motion at camera speed. A point behind a surface visible to the model camera can indicate
a wrong alignment, but moving past an edge can also reveal such points. The limit rejects frame
155. It misses rotations about the optical axis and detects the sideways motions of the synthetic
test scene only from 14 cm at 640 × 480 and 16 cm at 160 × 120. At 11 to 13 cm the ratios of
0.08 to 0.12 overlap those of right motions on fr1/desk.

The tracked comparisons of the two extra checks used the experimental 0.40 overlap rule as
their reference. The first runs stopped after 15 consecutive rejections. Adding the limit on
behind / inliers met all three initial criteria. The 15 runs without a wrong motion retained
bit-identical trajectories, wrong fusions fell from 29 to 7, and frames 0 to 154 of fr1/desk
were unchanged. Those runs could miss recovery after a loss. After these first runs and before
running to the end, a fourth criterion was added. The number of poses within 50 mm of the ground
truth must not fall.

For this criterion the error is the distance between camera positions, each trajectory expressed
in the frame of its first camera. A held pose repeats the last fused pose after a rejection.
The comparison covers ten runs of fr1/xyz taking every 4th to 8th frame at various offsets and
two of fr1/desk (from frame 0 and every 4th frame from frame 280). A wrong fusion still means a
motion error above 80 mm, irrespective of the accumulated position error.

| 2128 frames | Without the limit | With the limit |
|-------------|-------------------|----------------|
| Fused with a wrong motion | 59 | 12 |
| Fused with position error above 50 mm | 521 | 143 |
| Position error below 50 mm, fused or held | 889 | 723 |

The limit prevents many wrong fusions and reduces the number of frames fused far from their
true positions. On fr1/xyz with every fifth frame, the count within 50 mm rises from 54 to 125.
With every sixth frame starting at frame 5, it falls from 103 to 49. After a wrong fusion the
camera can come back within reach of the model. After a rejection the pose stays fixed and the
pipeline has no relocalization, so it can lose the rest of the run.

No plausibility check is added. The near fraction loses a run tracked without a wrong motion.
The limit on points behind the model fails the added criterion in aggregate and still misses
known wrong motions. It is worth testing again together with relocalization.

### 2026-12-23: Solve of the ICP on the device, commit ab8e842

The device solves the normal equations of the ICP and updates the pose itself. The host enqueues all
iterations of a frame and waits once, for the result, instead of after every iteration (see "Host
round trips or a solve on the device" in the [decisions](#decisions-on-real-data) of 2026-12-18).

The runs compare commit ab8e842 with the program before it, commit 4b57cff. Their outputs name the
revisions `d02dc7d` and `f673f10`, which have the same sources of the program. Both were built with the
`release` preset in the target `gpu` of `ci/Dockerfile`, limited to 2 CPUs, and ran in turn on the
machine of the baselines, on its integrated GPU (AMD Radeon Graphics, renoir, Mesa 26.2.4), which
also drives the display. Other work ran on the machine: the load average over one minute was 7 to 25
at the start of the runs.

#### Accuracy and robustness

The poses change by the rounding of the solver, which computes in float now, and with them, in some
frames, the iteration that falls below `IcpSettings::minUpdate`: 12.35 instead of 12.33 iterations per
frame on fr1/xyz and 13.79 instead of 13.94 on fr1/desk. All rules of `tools/compare_benchmark.sh` pass
with `--ignore-parameter normal_deriv_trunc_m`, against the baselines of the CPU ICP and of the ground
truth:

| Run | ATE RMSE, before / after | RPE (1 frame) RMSE after | Largest RPE (1 frame) after | First loss, before / after |
|-----|--------------------------|--------------------------|-----------------------------|----------------------------|
| fr1/xyz | 15.26 / 15.26 mm | 3.248 mm, 0.4861° | 10.67 mm, 1.785° | none / none |
| fr1/desk, frames 0 to 129 | 23.55 / 23.53 mm | 6.105 mm, 0.7945° | 18.24 mm, 2.177° | 156 / 156 (failure) |

Every run of a program writes the same trajectory. The runs with the tracker `gt` do not use the ICP and
keep theirs:

| Frame set | Tracker | `trajectory.txt` md5 before | after |
|-----------|---------|-----------------------------|-------|
| fr1/xyz | opencl | `896895c5124f01a47750d23186a0a0d2` | `8682570be44f66e21f7d529a23915d94` |
| fr1/desk | opencl | `62e4ac05353849480a5dd3a1aa732a04` | `f791506cde53a67e0ce95be8475f8276` |
| fr1/xyz | gt | `954bf774d61b14a27609b704bfdcfac5` | the same |
| fr1/desk | gt | `c59adf322b84d26777c151391e350eb7` | the same |

#### Speed

Three pairs of runs of each frame set, in which the order of the two programs alternated, over the
frames 10 to the last (fr1/desk: 10 to 155, which the ICP tracks). Median / p95 per frame, and the
ratios of the two, after to before:

| Frame set, pair | ICP before | ICP after | Ratio | Frame before | Frame after | Ratio |
|-----------------|------------|-----------|-------|--------------|-------------|-------|
| fr1/xyz, 1 | 48.3 / 78.0 ms | 17.4 / 54.0 ms | 0.36 / 0.69 | 122.8 / 481.5 ms | 84.3 / 116.4 ms | 0.69 / 0.24 |
| fr1/xyz, 2 | 35.3 / 102.0 ms | 7.9 / 78.6 ms | 0.22 / 0.77 | 126.0 / 262.2 ms | 95.9 / 245.3 ms | 0.76 / 0.94 |
| fr1/xyz, 3 | 67.4 / 126.0 ms | 13.8 / 48.8 ms | 0.21 / 0.39 | 150.0 / 219.6 ms | 95.9 / 151.2 ms | 0.64 / 0.69 |
| fr1/desk, 1 | 57.4 / 100.9 ms | 19.3 / 78.5 ms | 0.34 / 0.78 | 132.7 / 214.3 ms | 95.6 / 219.3 ms | 0.72 / 1.02 |
| fr1/desk, 2 | 74.6 / 138.3 ms | 22.6 / 67.9 ms | 0.30 / 0.49 | 157.2 / 221.8 ms | 99.3 / 157.8 ms | 0.63 / 0.71 |
| fr1/desk, 3 | 77.6 / 161.3 ms | 29.2 / 58.5 ms | 0.38 / 0.36 | 182.6 / 295.4 ms | 123.1 / 186.5 ms | 0.67 / 0.63 |

* The median of the ICP is at most 0.38 times that before the change in every pair, against a target
  of 0.6. All of these times are far above those of the calm session of 2026-12-18 (5.1 ms before the
  change), so the ratios hold for a busy machine. An earlier version of the kernel, compared in three
  sessions with the library of commit a8c2fdd, had ratios of 0.34 to 0.45.
* The p95 of the ICP meets its target of 0.5 in three of the six pairs. Waiting once does not avoid a
  stall of the machine, it only meets fewer of them. In the three earlier sessions the ratio was 0.30
  and 0.34 in one and 0.51 to 0.74 in the other two.
* **A frame that fails in its first iteration takes longer.** The host has enqueued all 19 iterations
  before it learns of the failure, and the kernels of the other 18 return at once but still have to be
  launched. In 280 of the 395 frames after the loss on fr1/desk the ICP finds too few inliers in the
  first iteration. It took 5.2 to 7.5 ms there in the medians of the runs before the change and 9.4 to
  20.0 ms after it. In the other 115, which nearly all run all iterations, it took 84.8 to 110.0 ms
  before and 25.4 to 58.7 ms after. The mean over all lost frames was 32 to 35 ms before and is 22 to
  24 ms after.
* The other stages do not change. Their times, and those of the runs with the tracker `gt`, differ in
  both directions with the load.

#### Where the time went

Measured with the earlier version of the kernel, which differs in its handling of values that are not
finite.

* The kernels are the small part. On a synthetic 640x480 frame at a load of 18 to 24, the kernels of
  19 iterations took 5.5 ms of the 20.4 ms of the ICP before the change, those of 8 iterations 1.3 ms of
  7.1 ms (medians of 60 runs). A reduction takes 0.46, 0.13 and 0.04 ms on the levels 0, 1 and 2, the
  solve on the device 0.04 ms, and the kernels of an iteration that returns at once 0.01 ms.
* A flush per launch costs several milliseconds per frame. `cl::EnqueueArgs` holds a copy of the
  queue, and the release of a copy flushes the queue. With one `cl::EnqueueArgs` per launch,
  a frame whose levels ended after 8 of the 19 iterations took 10.1 ms, with one per kernel and level
  4.3 ms; a frame with all 19 iterations 12.2 and 7.9 ms (medians of 100 runs, load 20 to 24).

#### Alternatives measured

Also with the earlier version of the kernel.

* The second half of the iterations of level 0 enqueued only if a first read shows that they are
  needed. Level 0 ends within 5 iterations in 80% of the frames of fr1/xyz and in 66% of those of
  fr1/desk, but the second read costs the others about 1.7 ms. In a pair of runs of each frame set the
  median of the ICP differed by 3% and 1%, in opposite directions. Not done: the single read is
  simpler.
* An earlier end of the coarse levels, at `minUpdate` times 2 and 4 on the levels 1 and 2. It saves
  0.48 iterations per frame on fr1/xyz and 0.23 on fr1/desk and changes the ATE of fr1/xyz by 0.002 mm,
  but in two pairs of runs of each frame set the ICP was not faster (ratios of the medians 1.08 and
  1.00). Not done.

### 2026-12-23: Search for the camera after a tracking failure

When the tracking of a frame fails, the pipeline searches the volume for the camera
(`Relocalizer` in [relocalizer.hpp](../src/kinfu/relocalizer.hpp), which describes the method). The search
takes effect only after a failure and, since 2026-12-24, when the tracking gets much worse (see "Wrong poses without a
failure before", also for what this changes in the runs described before it). With `--no-relocalization`, which
`tools/benchmark.sh` passes, the trajectories of fr1/xyz and fr1/desk are bit for bit those of commit ab8e842, and all
rules of `tools/compare_benchmark.sh` pass. fr1/xyz has no failure and the same trajectory with the search.

All runs were on the integrated GPU of the machine of the baselines, with the parameters of the benchmark
unless a table names others. Other work ran on the machine.

#### Accuracy after a loss

The error of a pose is its distance to the ground truth and the angle between the two, with the trajectory
aligned to the ground truth at the frames 0 to 139, before the first loss. A frame counts as *wrong* above
100 mm or 10°. The end is the median error of the fused frames from frame 400 on.

| fr1/desk, volume | Search | Lost frames | Fused frames, wrong ones | Largest error of a fused frame | End |
|------------------|--------|-------------|--------------------------|--------------------------------|-----|
| 3 m, 256 voxels | no | 395 (156 to 550) | 156, 1 | 85 mm, 10.3° | lost |
| 3 m, 256 voxels | yes | 112 (161 to 272) | 439, 5 | 134 mm, 11.0° | 25 mm, 1.4° |
| 4 m, 256 voxels | no | 59 in five intervals | 492, 335 | 1190 mm, 37.9° | 1118 mm, 14.3° |
| 4 m, 256 voxels | yes | 35 (159 to 193) | 516, 1 | 88 mm, 11.3° | 27 mm, 1.5° |
| 5 m, 427 voxels | yes | 26 (159 to 184) | 525, 3 | 95 mm, 11.3° | 28 mm, 1.5° |

From frame 156 on the camera turns by up to 6.7° per frame, and from about frame 240 on it looks past the
3 m volume. Without the search the camera of the 4 m volume comes back within reach of the tracking at a
wrong pose, and the model is built a second time next to the first one.

In copies of the sequences, parts were cut out, so that the camera jumps:

* fr1/xyz, four jumps: the camera was found at the first frame after each of them, 12 to 21 mm from the
  ground truth, like the frames tracked around them.
* fr3/long_office_household (6 m, 512 voxels, depth up to 4 m), five jumps over 2.2 to 4.7 s: the camera was
  found at the first frame after three of them, 25 to 57 mm from the ground truth. The fourth one leads to a
  part of the office that was not mapped. There the camera stayed lost for 628 frames, over the fifth jump,
  until it came back to a mapped part and was found 35 mm from the ground truth. Without the search it was
  lost from the first jump to the end, for 1671 of 1971 frames.
* fr1/room (5 m, 256 voxels, depth up to 4 m): the camera leaves the volume at frame 222 and was found at
  frame 974, when it came back, with the error of the frames before the loss (median 101 mm before and
  after it). With parts cut out it was found at the frames 793 and 847 (median 92 mm before the loss, 82 and
  94 mm after them).

#### Frames that the volume does not show

A frame fused at a wrong pose damages the model for good. To count how often this happens, the pipeline
mapped a sequence, lost the camera by an empty frame and then got frames of another sequence, or mirrored
frames of a sequence. Every one of them is searched for, and none should be fused.

| Model (256 voxels unless noted) | Frames | Fused |
|-------|--------|-------|
| fr1/desk, 4 m | 1243 of fr3/long_office_household, 551 mirrored of fr1/desk | 0 |
| fr1/xyz, 3 m | 1243 mirrored of fr3/long_office_household, 757 mirrored of fr1/xyz | 0 |
| fr3/long_office_household, 6 m, 512 voxels | 551 of fr1/desk, 657 of fr1/room, 829 mirrored of fr3/long_office_household | 0 |

These are 5831 frames. Since 2026-12-24 also a frame that the tracking accepts can be searched for (see "Wrong poses
without a failure before"), so the same frames were processed once more, each right after a frame that is tracked. One of
them was fused, a mirrored one of fr1/xyz that the version before fuses as well. Without the search 285 of the 757
mirrored frames of fr1/xyz are fused.

In the model of fr1/room, however, 15 frames of fr1/desk were accepted by a prototype
of the search, and rightly so: both show the same office, and the poses were 18 to 60 mm from the true ones.

#### The limits of the acceptance

The limits were chosen with a prototype of the search on fr1/xyz, fr1/desk, fr1/room and
fr3/long_office_household. At the poses that were found, at least 84% of the pixels for which both the frame
and the model have a depth agreed and at most 4.3% were behind the model. Of 567 alignments of foreign and
mirrored frames, those that came closest had 79% and 9.4%, and 74% and 4.2%. The limits are 80% and 5%. One
alignment of fr1/desk 183 mm off passed both and was rejected by the ratio of the eigenvalues, 1e-4 against
a limit of 1e-3. Since 2026-12-24 the limit of 5% is 10% as long as the tracking has not failed (see *Two limits*
below).

* **The check has to go on for some frames.** A first version trusted the tracking again after one frame.
  The pose of fr1/desk was found at frame 156 or 158 as well as the larger volumes track it, but the
  tracking drifted from there by up to 275 mm and 18° until frame 181, as it does in the 5 m volume of 256
  voxels without any failure before. After some frames the model contains the drift and agrees with it. In
  the first frames it does not: with the check of ten frames, the wrong frames fell from 60 to 5 (3 m), from
  26 to 1 (4 m) and from 73 to 3 (5 m, 427 voxels).
* **Not before a failure.** The same check before the fusion of every frame rejected well tracked frames
  of fr1/desk, 201 in one run. It would also change the runs that have no failure.
* **No confirmation by a second frame.** Fusing a frame only if the next one is found at a matching pose
  kept the camera of the 5 m volume lost for 97 frames instead of 11.

#### The comparison of the colors

Since 2026-12-24 a pose that the depths accept is dropped if the colors of the model there contradict those of the
frame, in the search and in the check of the tracked frames after a failure. `correlateColors` in
[color_consistency.hpp](../src/kinfu/color_consistency.hpp) describes the measure. It was computed at poses less than
100 mm and 10° from the ground truth that the depths accept, once with the colors of the frame and five times with
those of frames of other sequences:

| Sequences | Right poses | Least correlation | Foreign colors | Largest correlation |
|-----------|-------------|-------------------|----------------|---------------------|
| fr1/desk, fr1/xyz (the limit was chosen on these) | 266 | 0.63 | 1330 | 0.33 |
| fr1/room, fr3/long_office_household | 131 | 0.58 | 655 | 0.36 |

The limit is 0.38.

In the whole program without the limit of the next section, the frames 0 to 149 of fr1/desk were fused in the 4 m
volume, and then every sixth of the frames 0 to 299 was processed, each after an empty one. Of these 50 frames 28 were
fused, no matter whether they had their own colors, a fifth of the light, colors four times as bright, a blur of 60
pixels or no colors. With the colors of fr3/long_office_household or their own ones mirrored, none was.

With the comparison alone, the runs above have the same trajectories bit for bit: in none of them the camera meets a
second place of the same shape. Only a run of fr1/desk in a 5 m volume of 256 voxels differs, see *Drift*.

* **Light.** The least correlation of a right pose stayed above the limit with another white balance, with light that
  falls off to one side and with colors twice and four times as bright, which clips them (0.42). In a frame blurred
  over a fifth of its width, 1 of 266 right poses fell below it. In less than half of the light more and more frames
  have too little contrast for an answer, and with 15% of it none has enough. Then the depth decides alone.
* **It recognizes another place, not an inaccurate pose.** Of five poses that the depths accepted and that were 105
  to 250 mm off, it refused one.
* **Drift.** In a model that drift has smeared the correlation falls to the limit. In fr1/desk with the 5 m volume of
  256 voxels two alignments of frame 193 agreed with the depths, with correlations of 0.37 and 0.39 and both 0.15 m and
  13° from the ground truth. So the colors do not notice the drift; the limit of the next section does.

#### Views that can slide along the model

The limit of the ratio of the eigenvalues does not refuse every view that can slide along the model: the noise of the
model raises the ratio of an edge between two planes, and in the first frames that of a plane. So since 2026-12-24 a
pose is accepted only if every small rigid motion of the surface has at least 1.5e-4 of its mean square along the
normals, where the frame shows it (`leastVisibleMotion` in [visible_motion.hpp](../src/kinfu/visible_motion.hpp)).

Frames were aligned from starts up to 0.2 m and 10° from the true pose. The table counts the results that pass all
other limits, right ones (less than 20 mm off) and wrong ones (more than 50 mm). The synthetic frames show planes,
edges and clutter in models of 1 to 40 frames.

| Frames | Right poses | Refused before, now | Wrong poses | Accepted before, now |
|--------|-------------|---------------------|-------------|----------------------|
| synthetic, 1.6 and 2.6 m | 206 | 14, 14 | 1100 | 887, 5 |
| synthetic, 3.6 and 4.6 m | 23 | 6, 6 | 443 | 209, 2 |
| fr1/xyz | 498 | 74, 74 | 7 | 0, 0 |
| fr1/desk | 470 | 167, 170 | 26 | 2, 0 |
| fr1/room | 442 | 55, 55 | 45 | 19, 18 |
| fr3/long_office_household | 803 | 57, 57 | 10 | 0, 0 |

So the limit helps against sliding, not against the other wrong poses. At 5.6 m from the plane no alignment led to a
pose that passes the other limits.

* **The margin.** The largest share at a synthetic pose that had slid was 2.2e-4 up to 2.6 m and 3.8e-4 at 4.6 m. The
  right poses in the default scene of the tests, which determines the rotation about the optical axis badly, have at
  least 4.0e-4 from 1 m and 2.1e-4 from 1.4 and 1.6 m. A limit of 2e-4 would accept 5 instead of 7 of the synthetic
  wrong poses. On the recordings, all limits from 1e-4 to 3e-4 decide the same.
* **It does not replace the ratio.** Ten mirrored frames of fr1/desk pass all limits but that of the ratio, with shares
  of up to 1.9e-3.
* **No limit for the angle between the normals.** Each product of the sums takes one normal from the frame and one from
  the model, so that their noise averages out. A limit of 45° for the angle between the two, as the ICP has one of 20°,
  keeps the pixels where both are off to the same side. With it, 43 instead of 2 of the 443 wrong poses at 3.6 and
  4.6 m were accepted.
* **A pose that can slide is still an answer.** If the model agrees with the frame at one, also at the pose that the
  frame was tracked to, the camera is not found at another place.
* **It also refuses a surface that is not the one of the model.** Where the normals of the two contradict each other,
  they lower the share. In fr1/desk with the 5 m volume of 256 voxels, the pose at frame 193 in the part of the model
  that drift had smeared has a share of -8e-4. The camera was found at frame 202 instead, at the right place: 20
  frames were lost instead of 11, but only 27 fused frames were wrong instead of 63, all of them before the loss. In
  fr1/room with parts cut out, one of the frames after a loss was searched for instead of fused where the tracking had
  put it, 43 mm away, and 61 instead of 63 fused frames were wrong.

With the comparison of the colors and this limit, seven of nine runs on the four sequences have bit for bit the
trajectories that they had before; the two others are those named above. None of the 5831 frames above was fused.

The comparison of the colors and this limit together add 3 to 4 ms to the check of a tracked frame after a loss and 2 to
4 ms to a search, in the median of the differences between four pairs of runs with and without them on fr1/desk (4 m)
and fr1/xyz with parts cut out. The median of the searches on fr1/desk is 25 instead of 20 ms.

#### Wrong poses without a failure before

The tracking can end at a wrong pose and report `Ok`. Since 2026-12-24 a frame is checked without a failure before it if
its tracking went much worse than usual: with less than 0.75 times the inliers, as a share of its points, or more than
twice the residual of a moving mean over the fused frames. If the colors at the tracked pose contradict those of the
frame, the frame counts as failed. Otherwise the search looks for another pose, which replaces the tracked one if the
model there agrees with at least 1.1 times the pixels. The tracked pose stays without a search

* if the model agrees with the frame there, by the limits of a pose that is found, or
* if less than 3% of the pixels are behind the model there, or less than 3% in front of it. Then something was only
  added to the scene or only taken away. This holds at 826 of the 890 right poses counted below, but also at 70 of the
  153 wrong ones.

The next nine frames after a replaced pose are checked like those after a failure, with a larger limit for the pixels
behind the model, see *Two limits*.

The rules were chosen on 17 other thinned copies of the sequences and on the runs with all frames. The 16 runs of this
table were named before the first of them was made. In a copy with every nth frame the camera is n times as fast. A
fused frame is wrong if it is more than 100 mm or 10 degrees off. Here the ground truth is read 33 ms before the time of
the depth image, where its motions agree best with the tracked ones. Both versions of a run are aligned to it at the
same frames, those of the first 4.7 seconds before the first loss or found pose in either, and before a box appears or
is taken away. Frames before the one that places the volume do not count.

| Runs | Lost | Fused, wrong | Fused, right |
|------|------|--------------|--------------|
| fr1/xyz, every 4th to 8th frame, 6 runs | 22 → 18 | 58 → 0 | 738 → 800 |
| fr1/xyz, gaps of 31 frames, 2 runs | 0 → 47 | 463 → 0 | 803 → 1219 |
| fr1/desk (4 m), every 3rd or 4th frame, gaps of 31 frames, 3 runs | 233 → 233 | 3 → 3 | 543 → 543 |
| fr1/room, every 3rd frame, 2 runs | 580 → 537 | 134 → 76 | 162 → 263 |
| fr3/long_office_household, every 6th to 8th frame, 3 runs | 0 → 0 | 182 → 180 | 899 → 901 |
| All | 835 → 835 | 840 → 259 | 3145 → 3726 |

In no run more than 3 frames more are wrong. Most of the gain is one run: its 463 wrong frames follow one gap, after
which the model was built a second time beside the first one. Without that run 259 instead of 377 frames are wrong. In
fr1/desk and fr3/long_office_household the rules change next to nothing. The 180 wrong frames of the latter lie in a
part where the run with every frame has drifted by more than 100 mm as well, by up to 252 mm.

* **Runs with all frames.** fr1/xyz, and fr1/desk in the volumes of 4 m and of 5 m with 427 voxels, keep their
  trajectories bit for bit. In the 3 m volume the pose of frame 155 is replaced, one frame before the first failure: 10
  poses move by more than 1 mm, by up to 43 mm, and no frame more is lost or wrong. In the 5 m volume of 256 voxels the
  pose of frame 151 is replaced: 8 instead of 30 fused frames are wrong, but 51 instead of 20 lost. A lost frame keeps
  the pose before it, so the absolute trajectory error over all frames rises from 0.084 to 0.182 m. In fr1/room (5 m) it
  is that of frame 38: 128 instead of 213 frames are wrong, and the camera is found at frame 939 instead of 974; with
  parts cut out 60 instead of 100 are wrong, and it is found at 729 instead of 793, there 116 mm off.
* **Changes of the scene.** Boxes of about 10, 25 or 50% of the image were drawn into fr1/xyz and fr1/desk. In the 6
  runs in which they appear in the scene and disappear again, the trajectories are bit for bit the same, although 405
  more frames were checked. In 8 runs they are taken away after the model contained them: 6 are the same, and in the two
  others, of fr1/desk with a box from frame 0 to 299, 14 instead of 58 fused frames are wrong and 166 instead of 116
  lost. In the 6 runs in which they move through the view, 284 instead of 956 are wrong, 3223 instead of 2666 right and
  417 instead of 302 lost. These boxes have random colors. Dark and bright boxes of one color that cover 25 or 50% were
  drawn as well. The 8 runs in which they appear and disappear are again the same. In the 8 in which they move, 1390
  instead of 1670 frames are wrong, but 950 instead of 604 lost and 2892 instead of 2958 right: with 50% in fr1/xyz the
  colors do not contradict the wrong poses, and nothing changes.
* **A refusal can cost more than it saves.** In fr1/desk with a moving box of 50%, of all three colorings, a pose 105 mm
  off was refused, and the camera was lost for 340 frames instead of 191, with 201 instead of 353 right ones.
* **What has come into view does not count for the colors.** The search compares the difference of a cell from the mean
  of all cells around it. For a tracked pose only those count where the depths agree. With all of them, a dark box of
  one color that covers half of the image of fr1/desk changed the mean next to it so much that a pose 36 mm off was
  refused, with a correlation of 0.35 instead of 0.48, and 153 instead of 40 frames were lost. The suspicious frames of
  all runs but those with boxes of one color and four of fr1/desk with all frames were tracked to 890 right and 153
  wrong poses. 30 instead of 21 of the wrong ones are refused, and 2 of the right ones as before. These were 88 and 90
  mm off, and the search found the camera in the same frame. The other right poses correlate at least 0.46, and at least
  0.43 in the runs with boxes of one color.
* **Two limits.** Without a failure before, up to 10% of the pixels may be behind the model instead of 5%, in the search
  for a better pose and in the checks after it. With 5% everywhere, the camera stayed lost for good if its pose was
  replaced where a sphere had been taken away that covered 6% of the view. With 10% everywhere, a mirrored frame of a
  test scene was fused. With 10% also for the search after a refused pose, 51 of 757 mirrored frames of fr1/xyz were
  fused, each right after a tracked one: the first with 8.9% behind the model, the others in the model that it had
  spoiled. With 10% also for the checks after a failure, the drift in fr1/desk (4 m) after the first loss was accepted,
  and 32 instead of 4 frames were wrong.
* **Colors alone are not enough, and neither is the search.** In a first version of the rules, with the colors alone, 108
  instead of 58 frames were wrong in fr3/long_office_household with every 8th frame: the colors do not contradict a wrong
  step of 216 mm, with a correlation of 0.50. The search alone finds no better pose after the gap with the 463 wrong
  frames.
* **Runs that got worse.** Of the 42 runs without boxes, the 33 with thinned sequences and the 9 with all frames or with
  parts cut out, three have at least 5 wrong frames more or 5 right ones fewer. fr1/desk in the 5 m volume is described
  above. In one of the two runs of fr1/room with every second frame 49 instead of 44 are wrong, 191 instead of 233 right
  and 417 instead of 380 lost. In one of the two runs of fr3/long_office_household with every 7th frame 56 instead of 1
  are wrong, all in the part that drifts in the run with every frame, but 299 instead of 201 right and 0 instead of 153
  lost.

#### Time

In a run of fr1/desk with the benchmark parameters and the search, a lost frame needs 48 ms for it in the
median and 82 ms at the 95th percentile. The first frame of a loss, for which the views of the volume are
predicted, needs up to 146 ms. The check of a tracked frame after a loss takes 8 ms. Frames before the
first failure need no additional time, unless their tracking is suspicious: 7 to 9 ms in the median of each of three
runs with boxes, and up to 47 ms if the search has to look for a better pose.

The comparison of the colors adds about 2 ms to that check and 2 to 5 ms to a search that finds the camera, measured in
one process with the version before it, on the same frames and in both orders. A lost frame at which no pose agrees with
the depths needs nothing more, because the colors are read only after that.

#### 2026-12-24: The alignments of a search at the same time

The search aligned a frame from up to four starts one after the other and waited for the device after every
step. An iteration of the ICP on 160 x 120 pixels occupies only a small part of the GPU: 60 of them, with
the pyramid of the model, take 6.6 ms for one model, 25.5 ms for four one after the other and 6.1 ms for
four in one launch. So `Icp::trackAll` and `Preprocessing::computeModel` work on several models in one
launch, and the search waits once per step instead of once per step of each alignment.

The search before and after the change ran in one process on the same frames, in turns, on the integrated
GPU of the baselines. Other work ran on the machine. Medians, and the median of the ratios with its
quartiles:

| Lost frames | Before | After | Ratio |
|-------------|--------|-------|-------|
| fr1/desk, 4 m, 256 voxels | 77.9 ms | 36.8 ms | 0.44 (0.36 to 0.59) |
| fr1/room, 5 m, 256 voxels | 52.7 ms | 23.4 ms | 0.43 (0.35 to 0.52) |
| fr1/desk, 5 m, 427 voxels | 94.9 ms | 50.3 ms | 0.55 (0.49 to 0.59) |
| fr3/long_office_household, 6 m, 384 voxels | 32.9 ms | 18.1 ms | 0.60 (0.48 to 0.65) |

The first frame of a loss, for which the views are predicted, is not in the table: its ratio is 0.40 to 0.66.
The raycasts stay one launch per image, because one launch for all of them was not faster, so the gain is
smaller for fine volumes. Tracked frames and the check after a loss take as long as before.

The poses found are the same bit for bit: the trajectories of nine runs of the four sequences, with and
without parts cut out, did not change, and none of the 5831 frames above is fused.

Not done: a pipeline that does not wait between its stages. It saves 5 of 36 ms per tracked frame, but it
cannot measure the stages, and a profiling queue, which could, makes a frame 1.9 times slower.

#### What it does not solve

* The tracking can drift by small steps, none of which is suspicious. In fr1/desk with the 5 m volume of 256 voxels it
  did so from frame 155 on, until the pose was 0.2 m off. The model contains the drift then, and an alignment that
  starts at the true pose ends at the wrong one. The checks notice it only in the frames after a failure or after a pose
  that was replaced, as in this run now.
* A place of the same shape as another one that was not mapped is taken for it if its colors do not contradict:
  if they are similar, or if one of the two has little contrast, such as a white wall.
* A view that can slide along the model, such as the edge between a wall and the floor, is refused only after a
  failure, and the camera is then lost until it sees more. Before a failure the tracking reports `Ok` and does not
  notice a motion along the edge.
* If an object was moved, the model disagrees with the frame at the right pose on both sides, as it does at a wrong one.
  If there is a second place of the same shape and colors, the camera can be put there.
* If the colors refuse a tracked pose, or the tracking fails, where an object was taken away and more than 5% of the
  compared pixels are behind the model for that, the camera stays lost until it sees another part of the scene.
* A camera that has gone back to another part of the model can stay lost until its view no longer fits the pose of the
  last fused frame. This takes a view that the model explains there as well, such as that of a wall with some small
  objects in front of it, of which the model there shows only the wall. It did not happen in the runs above.
* The camera is not searched for in a provisional placement, that of the scan of a small object. A prototype
  that did fused none of the 144 frames lost in five parts of fr1/room and fr3/long_office_household with
  2 to 10% of the pixels within the depth range.
* The limits were measured with depths of up to 4 m. The tolerance of the comparison grows with the noise
  of the sensor, to 0.10 m at 3.75 m and 0.16 m at 5 m, so farther surfaces say less about a pose.
