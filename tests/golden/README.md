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

They pin the behaviour of the whole pipeline on a fixed input. A change of the toolchain or a
refactoring must reproduce them within the tolerances; the golden outputs are not regenerated
for such changes. If the toolchain changes the results, the tolerances may be raised, with the
measured differences documented below.

A deliberate change of the behaviour (for example of the raycast step) regenerates the golden
outputs in the same commit, and the commit message explains the differences.

## Tolerances

The tolerances are provisional. They were derived from runs with PoCL 5.0 on the CPU
(Ubuntu 24.04, OpenCV 4.6): repeated runs, runs with `POCL_WORK_GROUP_METHOD=cbs` and
`POCL_WORK_GROUP_METHOD=loopvec` and a run with `POCL_CPU_MAX_CU_NUM=1` all reproduced the
golden outputs bit for bit. The tolerances therefore only have to absorb differences that
these runs cannot show, such as other OpenCL implementations or library versions:

* `coverage` and `depth_difference_m` allow 2 units of the last printed digit (`2e-5`).
* `position_m` (`1e-5`) and `rotation_deg` (`0.005`) are about 5 times below the effect of
  halving the raycast step, which changes the ICP poses by up to `4.8e-5` m and `0.032`
  degrees, the coverage by up to `5e-5` and the mean absolute depth difference by up to
  `1e-4` m.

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
