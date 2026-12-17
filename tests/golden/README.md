# Golden outputs of the end-to-end tests

The end-to-end tests `e2e.groundtruth` and `e2e.icp` (see `tests/CMakeLists.txt`) run the
executable on the generated synthetic sequence (`make_synthetic_tum`, 6 frames) with a 3 m
volume of 192 voxels per side. Besides their absolute checks, they compare their outputs with
the golden outputs of a reference run in `groundtruth/` and `icp/`:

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

The number of frames, the timestamps and the frames whose tracking failed
(`Model agreement: skipped (tracking failed)`) must match exactly. The test
`golden.detects_differences` checks that `compare_golden` fails for differences in the trajectory
and in the model agreement, using the golden outputs of the two runs.

## What the golden outputs guard

They pin the behaviour of the whole pipeline on a fixed input, which is checked as well (see
[The input](#the-input)). A change of the toolchain or a refactoring must reproduce them within
the tolerances; the golden outputs are not regenerated for such changes. If the toolchain
changes the results, the tolerances may be raised, with the measured differences documented
below.

A deliberate change of the behaviour (for example of the raycast step) regenerates the golden
outputs in the same commit, and the commit message explains the differences.

## Tolerances

The tolerances are provisional. They were derived from runs with PoCL 5.0 on the CPU
(Ubuntu 24.04, OpenCV 4.6), with the model agreement printed with 8 significant digits, which
resolves about `1e-8` of the coverage and `1e-10` m of the mean absolute depth difference:

* Repeated runs, runs with `POCL_WORK_GROUP_METHOD=cbs` and `POCL_WORK_GROUP_METHOD=loopvec` and a
  run with `POCL_CPU_MAX_CU_NUM=1` all reproduced the golden outputs bit for bit. On this stack
  any tolerance above zero passes.
* Halving the raycast step, a small deliberate change of the behaviour, changes the ICP poses by
  up to `4.8e-5` m and `0.032` degrees, the coverage by up to `4.2e-5` and the mean absolute depth
  difference by up to `1.06e-4` m (`4.2e-5` and `1.04e-4` m in the ground truth run).

Every tolerance is set 4.2 to 6.4 times below that effect, so that such a change is detected:
`position_m` `1e-5`, `rotation_deg` `0.005`, `coverage` `1e-5` and `depth_difference_m` `2e-5`.
Other OpenCL implementations, library versions or compilers round differently; their
differences are measured when the toolchain changes, and the tolerances may then be raised with
the measured differences as justification.

The poses of the ICP run are most sensitive in the rotation about the optical axis. The scene,
two spheres in front of a fronto-parallel plane, constrains that rotation only weakly: the plane
does not change under it, the large sphere, which lies close to the optical axis, hardly, and
only the small sphere beside it constrains it. The ICP poses deviate from the ground truth by up
to 0.14 degrees about the optical axis but by at most 0.003 degrees about the other axes, and
halving the raycast step changes the rotation about the optical axis by up to 0.032 degrees and
about the other axes by at most 0.0005 degrees. Rounding differences, for example of another
toolchain, are amplified in this rotation as well, so a difference in `rotation_deg` is first of
all one about the optical axis.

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
build/tests/check_synthetic_tum --write build/tests/synthetic_tum tests/golden/synthetic_tum
```

## Regenerating the golden outputs

Run the two tests and copy their outputs from the build directory:

```sh
ctest --test-dir build -R 'e2e\.(groundtruth|icp)$'
for name in groundtruth icp; do
    cp build/tests/e2e_$name/trajectory.txt build/tests/e2e_$name/model_agreement.txt tests/golden/$name/
done
```

The tests fail in this run if the outputs differ from the previous golden outputs; the copied
outputs are complete nevertheless.
