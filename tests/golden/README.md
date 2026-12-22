# Golden outputs of the end-to-end tests

The end-to-end tests `e2e.groundtruth`, `e2e.opencl` and `e2e.opencl_tracking_failure`
(see `tests/CMakeLists.txt`) run the executable on the generated synthetic sequence
(`make_synthetic_tum`, 6 frames; the last test on the sequence whose frame 3 cannot be tracked)
with a 3 m volume of 192 voxels per side. Besides their absolute checks, they compare their
outputs with the golden outputs of a reference run in the directory of their name:

| File | Content |
|------|---------|
| `trajectory.txt` | the estimated trajectory as written by `--trajectory` |
| `model_agreement.txt` | the `Model agreement: ...` line of every frame |
| `tolerances.txt` | the largest allowed differences per frame |

`compare_golden` (called by `run_e2e.cmake`) compares every frame and prints the largest
differences together with the tolerances:

| Tolerance | Difference |
|-----------|------------|
| `position_m` | distance between the camera positions in m |
| `rotation_deg` | angle of the rotation between the camera orientations in degrees |
| `coverage` | absolute difference of the coverage of the model agreement |
| `depth_difference_m` | absolute difference of the mean absolute depth difference in m |

CTest shows this output only for failing tests. The output of all tests is in
`Testing/Temporary/LastTest.log` of the build directory. CI uploads it for every job as the
artifact `test-results-<job>`, together with the outputs of the end-to-end runs
(`tests/e2e_<name>/trajectory.txt` and `model_agreement.txt`).

The number of frames, the timestamps and the frames whose tracking failed
(`Model agreement: skipped (tracking failed)`) must match exactly. The test
`golden.detects_differences` checks that `compare_golden` fails for a difference in each of the four
quantities, in the trajectory and in the model agreement, and accepts half of each tolerance. It
writes the golden outputs and the outputs under test itself (two frames, its own tolerances), so
that neither the golden outputs of the runs above nor their tolerances can break it.

## What the golden outputs guard

They pin the behaviour of the whole pipeline on a fixed input, which is checked as well (see
[The input](#the-input)). A change of the toolchain or a refactoring must reproduce them within
the tolerances; the golden outputs are not regenerated for such changes. If the toolchain
changes the results, the tolerances may be raised, with the measured differences documented
below.

A deliberate change of the behaviour (for example of the raycast step) regenerates the golden
outputs in the same commit, and the commit message explains the differences.

## Tolerances

The golden outputs were recorded with PoCL 5.0 on the CPU (Ubuntu 24.04, GCC 13, OpenCV 4.6,
Eigen 3.4 without vectorization), with the model agreement printed with 8 significant digits,
which resolves about `1e-8` of the coverage and `1e-10` m of the mean absolute depth difference.
The tolerances were derived from runs on this stack:

* Repeated runs, runs with `POCL_WORK_GROUP_METHOD=cbs` and `POCL_WORK_GROUP_METHOD=loopvec` and a
  run with `POCL_CPU_MAX_CU_NUM=1` all reproduced the golden outputs bit for bit. On this stack
  any tolerance above zero passes.
* Halving the raycast step, a small deliberate change of the behaviour, changes the coverage by
  up to `4.2e-5` and the mean absolute depth difference by up to `1.04e-4` m in the ground truth
  run, and changed the poses of the CPU ICP run, which existed then (see
  [Retired](#retired-the-cpu-icp-outputs)), by up to `4.8e-5` m and `0.032` degrees.

Every tolerance was set 4.2 to 6.4 times below that effect, so that such a change is detected:
`position_m` `1e-5`, `rotation_deg` `0.005`, `coverage` `1e-5` and `depth_difference_m` `2e-5`.
Other OpenCL implementations, library versions or compilers round differently; their
differences are measured when the toolchain changes, and the tolerances may then be raised with
the measured differences as justification.

### Ubuntu 24.04 to 26.04

Ubuntu 26.04 brings GCC 15, OpenCV 4.10 and PoCL 6.0, and the project lets Eigen vectorize.
Largest differences per frame from the golden outputs on Ubuntu 26.04, on an AMD Ryzen 5 7430U
with 2 PoCL threads:

| Run | Position | Rotation | Coverage | Mean absolute depth difference |
|-----|----------|----------|----------|--------------------------------|
| ground truth | `1.9e-7` m | `5.1e-6`° | 0 | `3.7e-8` m |

Clang 21 (Release) and GCC 15 with AddressSanitizer and UndefinedBehaviorSanitizer (Debug) give the
same outputs as GCC 15 (Release), and so do repeated runs, runs with `POCL_WORK_GROUP_METHOD=cbs`
and `POCL_WORK_GROUP_METHOD=loopvec` and a run with `POCL_CPU_MAX_CU_NUM=1`.

The ground truth run differs only through the vectorization of Eigen: built with it on Ubuntu
24.04, it gives the same outputs as on 26.04, and built without it on 26.04, it reproduces the
golden outputs bit for bit. The OpenCL kernels compute the same model with PoCL 6.0 as with 5.0.
The CPU ICP run, which the table of the [retired outputs](#retired-the-cpu-icp-outputs) lists as
well, differed more.

The generated sequence (see [The input](#the-input)) differs from the reference values in one
pose value, the x coordinate of the camera in frame 1, by `1e-7` (`0.7816841` instead of
`0.7816840`), also a rounding difference of the vectorized Eigen. The images are identical.

### Poses in double precision

The camera poses are composed in double precision and rounded to float only for the kernels;
before, the motions of the ICP were accumulated, and the poses composed and inverted, in float. The
kernels therefore see poses that differ by rounding, and the trajectory is written with the poses
in double. Largest differences per frame from the golden outputs and from the outputs before the
change (those of the move to Ubuntu 26.04 above), on the same CPU with PoCL 6.0:

| Run | Position | Rotation | Coverage | Mean absolute depth difference |
|-----|----------|----------|----------|--------------------------------|
| ground truth, from the golden outputs | `2.1e-7` m | `4.0e-6`° | 0 | `1.9e-6` m (frame 3) |
| ground truth, from the outputs before | `1.2e-7` m | `2.2e-6`° | 0 | `1.9e-6` m (frame 3) |

All differences are within the tolerances, which stay. In ground truth mode the trajectory is now
the ground truth up to the rounding of double (ATE `4.1e-13` m instead of `6e-8` m), which
`e2e.groundtruth` checks.

### Placement of the volume from the depth

The first frame places the volume on the centroid of its measured points. They are now
back-projected from the depth of the frame on the host, in double, instead of taken from a vertex
map computed in float on the device, so the volume moves by the rounding of that map. Largest
differences per frame from the golden outputs and from the outputs before the change (those of
the poses in double above), on the same CPU with PoCL 6.0:

| Run | Position | Rotation | Coverage | Mean absolute depth difference |
|-----|----------|----------|----------|--------------------------------|
| ground truth, from the golden outputs | `1.9e-7` m | `3.4e-6`° | 0 | `1.9e-6` m (frame 3) |
| ground truth, from the outputs before | `2.4e-8` m | 0 | 0 | `2.3e-9` m |

All differences are within the tolerances, which stay. On the integrated GPU of the same machine
(AMD Radeon Graphics, Mesa rusticl), the differences of the ground truth run from the outputs
before are of the same order: `2.4e-8` m in the position and `2.0e-6` m in the mean absolute depth
difference (frame 3).

### The OpenCL ICP

The tracking of the pipeline (`--tracker opencl`) got golden outputs when it became the default
tracker, so that the pull request that removed the CPU ICP and its golden outputs was guarded by
golden outputs that it did not change. `opencl/` and `opencl_tracking_failure/` were recorded with
PoCL 6.0 on the CPU of the measurements above (2 threads), GCC 15, release preset. Their poses and
model agreement are compared like those of the other runs; the frame whose tracking fails in
`opencl_tracking_failure` must fail exactly. Largest differences per frame from the golden
outputs:

| Run | Position | Rotation | Coverage | Mean absolute depth difference |
|-----|----------|----------|----------|--------------------------------|
| repeated, `POCL_WORK_GROUP_METHOD=loopvec`, `POCL_CPU_MAX_CU_NUM=1`, Clang 21 (Release), GCC 15 with AddressSanitizer and UndefinedBehaviorSanitizer (Debug) | 0 | 0 | 0 | 0 |
| integrated GPU (AMD Radeon Graphics, Mesa rusticl), `opencl` | `2.2e-7` m | `4.9e-5`° | 0 | `5.4e-8` m |
| integrated GPU, `opencl_tracking_failure` | `2.5e-7` m | `1.1e-5`° | 0 | `1.8e-6` m |
| raycast step halved, `opencl` | `6.6e-6` m | `0.013`° | `3.9e-5` | `1.2e-4` m |
| raycast step halved, `opencl_tracking_failure` | `1.2e-5` m | `0.019`° | `2.9e-5` | `9.0e-5` m |
| `IcpSettings::minUpdate` ten times larger, `opencl` | `7.5e-6` m | `0.011`° | `3.3e-6` | `2.0e-5` m |
| `IcpSettings::minUpdate` ten times larger, `opencl_tracking_failure` | `4.7e-6` m | `0.0043`° | 0 | `8.0e-6` m |

The tolerances, the same for both runs, are `position_m` `1e-6`, `rotation_deg` `0.001`, `coverage`
`1e-5` and `depth_difference_m` `2e-5`. The coverage and the depth tolerance are those of the
ground truth run, whose model the same kernels compute; halving the raycast step exceeds them by 2.9
to 6 times. The poses of the OpenCL ICP are less sensitive than those of the CPU ICP: the rounding
of another device moves them by at most `2.5e-7` m and `4.9e-5`°, 4 and 20 times below their
tolerances, while both deliberate changes exceed the position tolerance by 4.7 to 12 times and the
rotation tolerance by 4.3 to 19 times. Changes of the ICP smaller than that pass, for example the
change of the early exit of a level from updates below `1e-6` rad and `1e-6` m to displacements below
`1e-5` m, which moved these poses by at most `1.1e-7` m and `4.5e-5`°, as much as another device.

With `POCL_WORK_GROUP_METHOD=cbs`, PoCL 6.0 crashes when it runs `icp_reduce`, at the first tracked
frame and also in the reduction tests of the kernel, with every work-group size, so that method could
not be measured. The defect is in PoCL, not in the kernel: that method keeps a private array that is
used after a barrier once per work-item, one copy after the other, and writes them with instructions
that need addresses aligned to 16 bytes (`vmovaps`), which the copies of 31 floats, the size of the
sums, do not have. A kernel of four lines with such an array crashes in the same way. Arrays of 32
and 33 floats both work, so alignment explains the faulting instruction but not which sizes crash.
Without the variable, PoCL gives the outputs of `loopvec` bit for bit.

### The solve on the device

The device solves the normal equations of the ICP itself (`icp_solve` in `src/kinfu/kernels/icp.cl`), in
float, and hands the pose of an iteration on to the next one in float. Before, the host solved them in
double after every iteration. `opencl/` and `opencl_tracking_failure/` were recorded again for this
deliberate change, on the stack of the measurements above. Largest differences per frame from the
golden outputs before the change, and of the integrated GPU from the new ones:

| Run | Position | Rotation | Coverage | Mean absolute depth difference |
|-----|----------|----------|----------|--------------------------------|
| `opencl`, from the golden outputs before | `4.3e-7` m | `4.6e-4`° (frame 3) | 0 | `9.7e-8` m |
| `opencl_tracking_failure`, from the golden outputs before | `1.6e-7` m | `2.9e-6`° | 0 | `3.4e-8` m |
| integrated GPU, `opencl` | `2.9e-7` m | `4.5e-4`° (frame 3) | 0 | `5.7e-8` m |
| integrated GPU, `opencl_tracking_failure` | `1.7e-7` m | `2.9e-6`° | 0 | `1.8e-6` m |

The rotation of frame 3 stands out because level 0 ends after 3 iterations there instead of 4: the
update of the third one lies so close to `IcpSettings::minUpdate` that the rounding decides. The rotation
about the optical axis, which the scene constrains only weakly, differs by that last update. The
rotation tolerance of `0.001`° is 2.2 times that difference and stays, 4 times below the smallest effect
of the deliberate changes above; the position stays 2.3 times below its tolerance. The outputs of the
ground truth run do not change.

## Retired: the CPU ICP outputs

`icp/` held the golden outputs of `e2e.icp`, the run with the ICP of OpenCV (`--tracker cpu`),
with the tolerances `position_m` `1e-5`, `rotation_deg` `0.01`, `coverage` `1e-5` and
`depth_difference_m` `4e-5`. They were deleted together with the CPU ICP and its end-to-end tests;
`opencl/` and `opencl_tracking_failure/` guard the tracking of the program since then. The
margin of the rotation tolerance was thin on the integrated GPU (97% of it, see below), which the
removal resolves instead of widening the tolerance. The measurements below describe a program that
no longer exists; they are kept because the tolerances of the ground truth run and of the OpenCL
ICP were derived beside them.

The poses of the ICP run were most sensitive in the rotation about the optical axis. The scene,
two spheres in front of a fronto-parallel plane, constrains that rotation only weakly: the plane
does not change under it, the large sphere, which lies close to the optical axis, hardly, and
only the small sphere beside it constrains it. The ICP poses deviated from the ground truth by up
to 0.14 degrees about the optical axis but by at most 0.003 degrees about the other axes, and
halving the raycast step changed the rotation about the optical axis by up to 0.032 degrees and
about the other axes by at most 0.0005 degrees. Rounding differences, for example of another
toolchain, were amplified in this rotation as well. Since the move to Ubuntu 26.04, the ICP run
allowed `0.01` degrees and a mean absolute depth difference of `4e-5` m, 3.2 and 2.6 times below
the effect of halving the raycast step.

Largest differences per frame from the golden outputs on Ubuntu 26.04, on the CPU of the
measurements above (AMD Ryzen 5 7430U, 2 PoCL threads):

| Run | Position | Rotation | Coverage | Mean absolute depth difference |
|-----|----------|----------|----------|--------------------------------|
| ICP | `1.7e-6` m | `0.0054`° (frame 4) | 0 | `2.0e-5` m (frame 4) |
| ICP, Eigen not vectorized | `2.6e-6` m | `0.0057`° (frame 4) | 0 | `1.5e-5` m (frame 4) |

* The differences of the ICP run arose in the tracking on the host, the CPU ICP of OpenCV and the
  code around it. The vectorization of Eigen was only a small part of them: it changed the ICP run
  by at most `4.5e-7` m, `3.2e-4`° and `1.9e-6` m of mean absolute depth difference on Ubuntu
  24.04 and by `1.2e-6` m, `3.6e-4`° and `4.7e-6` m on 26.04, and without it the differences from
  the golden outputs were as large.
* The rotation of the ICP run, about the optical axis, and its mean absolute depth difference in
  frame 4 (`0.0024015725` m on Ubuntu 24.04, `0.0023815136` m on 26.04) exceeded the tolerances
  `0.005`° and `2e-5` m. These two tolerances of the ICP run were raised to `0.01`° and `4e-5` m,
  1.9 and 2.0 times the measured differences. The measured differences of the other quantities
  were at least 6 times below their tolerances, which stayed.

The margin of the ICP rotation was not large. `e2e.icp_tracking_failure`, which had no golden
outputs, moved by up to `9.1e-6` m and `0.0147`° between the two stacks (frame 5, two frames after
the frame whose tracking fails), more than the rotation tolerance of the ICP run, its coverage by
`3.3e-6` and its mean absolute depth difference by `6.5e-6` m. Only the CPU above was measured, not
those of the CI runners.

The change to poses in double precision (see above) and the placement of the volume from the
depth (see above) moved the ICP run by these largest differences per frame, from the golden
outputs and from the outputs before the change:

| Run | Position | Rotation | Coverage | Mean absolute depth difference |
|-----|----------|----------|----------|--------------------------------|
| poses in double, from the golden outputs | `2.7e-6` m | `0.0041`° (frame 3) | `3.3e-6` | `2.3e-5` m (frame 4) |
| poses in double, from the outputs before | `1.6e-6` m | `0.0019`° (frame 4) | `3.3e-6` | `2.8e-6` m |
| poses in double, untrackable frame, from the outputs before | `1.0e-6` m | `0.0010`° | 0 | `1.9e-6` m |
| placement from the depth, from the golden outputs | `2.5e-6` m | `0.0060`° (frame 4) | 0 | `1.5e-5` m (frame 4) |
| placement from the depth, from the outputs before | `1.6e-6` m | `0.0025`° (frame 4) | `3.3e-6` | `7.5e-6` m (frame 4) |
| placement from the depth, untrackable frame, from the outputs before | `1.3e-6` m | `0.00062`° | 0 | `1.8e-6` m |

The change of the ICP run by the poses in double was 17 times smaller in the rotation and 37
times smaller in the mean absolute depth difference than the effect of halving the raycast step.
The CPU ICP amplified the shift of the volume by `2.4e-8` m to differences of up to `1.6e-6` m
and `0.0025`°, as it amplified other rounding differences; the rotation of the ICP run then used
60% of its tolerance of `0.01`°.

On the integrated GPU of the same machine (AMD Radeon Graphics, Mesa rusticl), the differences of
the ICP runs from the outputs before the placement from the depth were up to `3.9e-6` m,
`0.008`° and `1.9e-5` m. From the golden outputs, the rotation of the ICP run grew there from
`0.0070`° to `0.0097`° (frame 4), 97% of its tolerance. The tolerances belonged to the stack
above, which CI runs; on this GPU the ICP run still passed, with little margin.

## The input

The sequence is written by `make_synthetic_tum`, which is built with the toolchain under test, so
a toolchain change can change the input of the golden outputs as well. Built with FMA
contraction (`-march=haswell -ffp-contract=fast`) or with x87 arithmetic (`-mfpmath=387`),
`make_synthetic_tum` rounds the depth of 43 to 234 pixels per image the other way, a difference
of 1 unit (0.2 mm), and at most one pixel per image at the silhouette of a sphere hits the other
surface, a difference of up to 2956 units. A pose value changes in the last of its 7 printed
decimals, even with a build outside of CMake with the same optimization flags.

`golden.dataset` therefore compares the generated sequence with the reference values in
`synthetic_tum/` with `check_synthetic_tum`, within the tolerances in
`synthetic_tum/tolerances.txt`:

| Files | Reference | Compared |
|-------|-----------|----------|
| `groundtruth.txt`, `rgbd_assoc_poses.txt` | copies | lines, timestamps and file names exactly; every pose value within `pose_value` (`1e-6`), since the poses are float values printed with 7 decimals, finer than the rounding noise of float |
| depth images | `images.txt`: the number of valid pixels and the sums of the depth units over 8 x 8 blocks | the number of valid pixels exactly; the sum of the absolute differences of the block sums within `depth_block_sums` (`10000` units) |
| color images | `images.txt`: the number of pixels of every color | the number of colors exactly; every color within `color_value` (`1`) of the closest reference color, because two colors of the scene are 8 bit roundings of float values that lie exactly at x.5; the number of pixels of every color within `color_count` (`10`) |

The builds above stay below a third of the tolerances: `1e-7` in the poses, at most 3125 units in
the block sums of an image and 1 in the pixel count of a color. A pixel rounded the other way adds
1 unit to the block sums, a pixel at a silhouette up to about 3000, so `depth_block_sums` allows a
few hundred roundings and two or three silhouette pixels; a change of every depth by half a unit,
such as a camera 0.1 mm further away, adds about 150000. The test prints the differences it finds,
so a change of the input within the tolerances is visible in its output.
`golden.dataset_detects_differences` checks that the sequence with an untrackable frame differs
in exactly the files of that frame.

If `golden.dataset` fails after a toolchain change, the toolchain changed the input of the golden
outputs beyond rounding, which has to be understood before the golden outputs can be judged. A
deliberate change of the sequence rewrites the reference values (not the tolerances):

```sh
build/release/tests/check_synthetic_tum --write build/release/tests/synthetic_tum tests/golden/synthetic_tum
```

## Regenerating the golden outputs

Run the tests and copy their outputs from the build directory:

```sh
ctest --preset release -R 'e2e\.(groundtruth|opencl|opencl_tracking_failure)$'
for name in groundtruth opencl opencl_tracking_failure; do
    cp build/release/tests/e2e_$name/trajectory.txt build/release/tests/e2e_$name/model_agreement.txt tests/golden/$name/
done
```

The tests fail in this run if the outputs differ from the previous golden outputs; the copied
outputs are complete nevertheless.
