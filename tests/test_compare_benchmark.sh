#!/bin/sh
# Tests tools/compare_benchmark.sh on generated benchmark outputs: a run passes against an
# identical baseline, and every injected change fails exactly the rules that it violates.
#
#   test_compare_benchmark.sh <compare_benchmark.sh> <build dir> <work dir>
#
# The generated sequence has 600 frames with a smooth ground truth trajectory. The baseline
# estimate adds uniform noise of up to 8 mm per axis to the positions and up to 0.2 degrees per
# axis to the orientations, so that single outliers of a few cm stay within the RMSE limits of
# the acceptance rule and only the rule aimed at fails.
set -eu
export LC_ALL=C

[ $# -eq 3 ] || { echo "usage: $0 <compare_benchmark.sh> <build dir> <work dir>" >&2; exit 2; }
compare=$1
build_dir=$2
work=$3
rm -rf "$work"
mkdir -p "$work/data/synthetic" "$work/icp" "$work/groundtruth" "$work/groundtruth_8_digits"

# The outputs of tools/benchmark.sh that compare_benchmark.sh reads, for an ICP run and for two
# ground truth runs that print the model agreement with 5 decimals (like the baselines recorded
# before 8 significant digits) and with 8 significant digits
awk -v frames=600 -v work="$work" '
    # r = a * b for quaternions (x, y, z, w)
    function multiply(a, b, r) {
        r[1] = a[4] * b[1] + a[1] * b[4] + a[2] * b[3] - a[3] * b[2]
        r[2] = a[4] * b[2] - a[1] * b[3] + a[2] * b[4] + a[3] * b[1]
        r[3] = a[4] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[4]
        r[4] = a[4] * b[4] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
    }
    # The quaternion of the rotation vector (x, y, z) in radians
    function rotation(x, y, z, q,    angle, s) {
        angle = sqrt(x * x + y * y + z * z)
        s = angle > 0 ? sin(angle / 2) / angle : 0.5
        q[1] = x * s; q[2] = y * s; q[3] = z * s; q[4] = cos(angle / 2)
    }
    # Deterministic noise, uniform in [-1, 1] (Park and Miller; the products are exact in doubles)
    function noise() {
        seed = (seed * 16807) % 2147483647
        return 2 * seed / 2147483647 - 1
    }
    function pose(file, t, x, y, z, q) {
        printf "%s %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n", t, x, y, z, q[1], q[2], q[3], q[4] > file
    }
    function summary(dir, use_icp) {
        file = dir "/summary.txt"
        print "revision baseline" > file
        print "dataset synthetic" > file
        print "frame_set.cksum 123456789" > file
        print "parameters.use_icp " use_icp > file
        print "parameters.max_frames 0" > file
        print "parameters.volume_res 256" > file
        print "parameters.volume_size_m 3" > file
        header = "frame,tracked,coverage,mean_abs_depth_diff_m,frame_ms,icp_ms,tsdf_integration_ms,raycast_ms"
        print header > (dir "/frames.csv")
        print "# estimated camera poses T_volume_camera\n# timestamp tx ty tz qx qy qz qw" > (dir "/trajectory.txt")
    }
    BEGIN {
        seed = 1
        degree = atan2(0, -1) / 180
        groundtruth = work "/data/synthetic/groundtruth.txt"
        print "# timestamp tx ty tz qx qy qz qw" > groundtruth
        summary(work "/icp", 1)
        summary(work "/groundtruth", 0)
        summary(work "/groundtruth_8_digits", 0)
        for (i = 0; i < frames; i++) {
            t = sprintf("%.6f", 1000 + i / 30)
            # About 3 mm and 0.1 degrees per frame
            x = 0.3 * sin(0.01 * i); y = 0.1 * cos(0.013 * i); z = 0.0005 * i
            rotation(0.2 * sin(0.007 * i), 0.1 * sin(0.011 * i), 0.05 * sin(0.005 * i), q)
            pose(groundtruth, t, x, y, z, q)
            pose(work "/groundtruth/trajectory.txt", t, x, y, z, q)
            pose(work "/groundtruth_8_digits/trajectory.txt", t, x, y, z, q)
            rotation(0.2 * degree * noise(), 0.2 * degree * noise(), 0.2 * degree * noise(), n)
            multiply(q, n, estimate)
            pose(work "/icp/trajectory.txt", t, x + 0.008 * noise(), y + 0.008 * noise(), z + 0.008 * noise(), estimate)
            coverage = 0.95 + 0.04 * sin(0.05 * i); depth = 0.004 + 0.001 * cos(0.07 * i)
            printf "%d,1,%.8g,%.8g,100,10,20,60\n", i, coverage, depth > (work "/icp/frames.csv")
            printf "%d,1,%.5f,%.5f,100,,20,60\n", i, coverage, depth > (work "/groundtruth/frames.csv")
            printf "%d,1,%.8g,%.8g,100,,20,60\n", i, coverage, depth > (work "/groundtruth_8_digits/frames.csv")
        }
    }'

# Changes of a copied run
copy_run() {
    rm -rf "$2"
    cp -R "$1" "$2"
}

set_summary() {
    awk -v key="$2" -v value="$3" '$1 == key { $0 = key " " value } { print }' "$1/summary.txt" > "$1/summary.tmp"
    mv "$1/summary.tmp" "$1/summary.txt"
}

# Moves the camera positions of frames <first> to <last> by <dx> m along x
move_poses() {
    awk -v first="$2" -v last="$3" -v dx="$4" '
        /^#/ { print; next }
        { if (n >= first && n <= last) $2 = sprintf("%.9f", $2 + dx); n++; print }' "$1/trajectory.txt" > "$1/trajectory.tmp"
    mv "$1/trajectory.tmp" "$1/trajectory.txt"
}

# Adds a drift of <rate> m per frame along x
drift() {
    awk -v rate="$2" '/^#/ { print; next } { $2 = sprintf("%.9f", $2 + rate * n++); print }' "$1/trajectory.txt" > "$1/trajectory.tmp"
    mv "$1/trajectory.tmp" "$1/trajectory.txt"
}

# The tracking of a frame fails like in the executable: the frame keeps the pose of the previous
# frame and has no model agreement and no fusion timings
fail_frame() {
    awk -F, -v OFS=, -v frame="$2" '$1 == frame { $2 = 0; $3 = ""; $4 = ""; $7 = ""; $8 = "" } { print }' "$1/frames.csv" > "$1/frames.tmp"
    mv "$1/frames.tmp" "$1/frames.csv"
    awk -v frame="$2" '
        /^#/ { print; next }
        { if (n == frame) { $0 = $1 " " previous } else { previous = $0; sub(/^[^ ]+ /, "", previous) } n++; print }' \
        "$1/trajectory.txt" > "$1/trajectory.tmp"
    mv "$1/trajectory.tmp" "$1/trajectory.txt"
}

# Adds <delta> to column <column> (3: coverage, 4: mean absolute depth difference) of a frame
change_agreement() {
    awk -F, -v OFS=, -v frame="$2" -v column="$3" -v delta="$4" '$1 == frame { $column = sprintf("%.8g", $column + delta) } { print }' \
        "$1/frames.csv" > "$1/frames.tmp"
    mv "$1/frames.tmp" "$1/frames.csv"
}

# Runs compare_benchmark.sh with the given arguments, with the build directory under test
run_compare() {
    sh "$compare" --build-dir "$build_dir" --data-dir "$work/data" "$@"
}

errors=0
# Runs compare_benchmark.sh with the given arguments and checks its exit code, the rules it
# reports as failed (in the order of the output) and, unless empty, a text of its output.
#   check <name> <exit code> "<failed rules>" "<text>" <arguments>...
check() {
    name=$1 code=$2 rules=$3 text=$4
    shift 4
    status=0
    run_compare "$@" > "$work/$name.out" 2>&1 || status=$?
    failed=$(sed -n 's/^FAIL \([^:]*\):.*/\1/p' "$work/$name.out" | tr '\n' ' ' | sed 's/ $//')
    if [ "$status" -ne "$code" ] || [ "$failed" != "$rules" ] || { [ -n "$text" ] && ! grep -q -F -- "$text" "$work/$name.out"; }; then
        echo "FAILED $name: exit code $status, failed rules [$failed]; expected $code, [$rules]${text:+ and the text '$text'}"
        sed 's/^/    /' "$work/$name.out"
        errors=$((errors + 1))
    else
        echo "ok $name"
    fi
}

# xyz rules
copy_run "$work/icp" "$work/icp_copy"
set_summary "$work/icp_copy" revision candidate
check xyz_identical 0 "" "RESULT PASS" --rules xyz "$work/icp" "$work/icp_copy"
# The tracker of a run: recorded by tools/benchmark.sh, the ICP of OpenCV for the earlier runs that
# record parameters.use_icp only
check tracker_of_earlier_runs 0 "" "baseline $work/icp (revision baseline, tracker cpu, 600 frames)" \
    --rules xyz "$work/icp" "$work/icp_copy"
# A run of the OpenCL ICP, with the columns that tools/benchmark.sh writes since the pipeline tracks
# the camera after those of the baselines: the first frame is not tracked
copy_run "$work/icp" "$work/opencl"
echo "tracker opencl" >> "$work/opencl/summary.txt"
awk -F, -v OFS=, '
    NR == 1 {
        print $0, "preprocessing_ms,model_pyramid_ms,tracking_ms,status,iterations_l0,iterations_l1,iterations_l2" \
                  ",inliers,valid_points,rmse_m,min_eigenvalue_ratio,constrained_directions,converged"
        next
    }
    $1 == 0 { $6 = ""; print $0, "4,1,,,,,,,,,,,"; next }
    { $6 = 5; print $0, "4,1,10,Ok,4,2,3,1000,1200,0.001,0.01,6,1" }' "$work/opencl/frames.csv" > "$work/opencl/frames.tmp"
mv "$work/opencl/frames.tmp" "$work/opencl/frames.csv"
check tracker_recorded 0 "" "candidate $work/opencl (revision baseline, tracker opencl, 600 frames)" \
    --rules xyz "$work/icp" "$work/opencl"
copy_run "$work/opencl" "$work/opencl_failure"
fail_frame "$work/opencl_failure" 300
awk -F, -v OFS=, '$1 == 300 { $10 = ""; $11 = 9; $12 = "NotEnoughCorrespondences" } { print }' \
    "$work/opencl_failure/frames.csv" > "$work/opencl_failure/frames.tmp"
mv "$work/opencl_failure/frames.tmp" "$work/opencl_failure/frames.csv"
check opencl_failure 1 "failures" "1 tracking failures" --rules xyz "$work/icp" "$work/opencl_failure"
# One pose 7 cm off: its two pairs exceed 5 cm, the RMSE and the p99 of the 599 pairs stay within 1.1 x
copy_run "$work/icp" "$work/jump"
move_poses "$work/jump" 300 300 0.07
check xyz_jump 1 "jumps" "" --rules xyz "$work/icp" "$work/jump"
copy_run "$work/icp" "$work/failure"
fail_frame "$work/failure" 300
check xyz_failure 1 "failures" "1 tracking failures" --rules xyz "$work/icp" "$work/failure"
# 0.1 mm per frame, 6 cm at the end, hardly changes the RPE over one frame
copy_run "$work/icp" "$work/drift"
drift "$work/drift" 0.0001
check xyz_ate 1 "ate" "" --rules xyz "$work/icp" "$work/drift"

# desk rules, the prefix gate D1 on the first 200 frames. The baseline loses the camera at frame
# 400 (it slips by 10 cm) and fails to track frames 450 to 459.
make_desk_run() {   # <dir> <frame of the slip>
    copy_run "$work/icp" "$1"
    move_poses "$1" "$2" 599 0.1
    for frame in 450 451 452 453 454 455 456 457 458 459; do
        fail_frame "$1" $frame
    done
}
make_desk_run "$work/desk" 400
copy_run "$work/desk" "$work/desk_copy"
check desk_identical 0 "" "PASS D2.loss: first loss event frame 400 (jump of the tracked poses), baseline frame 400" \
    --rules desk --prefix 200 "$work/desk" "$work/desk_copy"
check desk_no_loss 0 "" "PASS D2.loss: first loss event none, baseline none" --rules desk --prefix 200 "$work/icp" "$work/icp_copy"
make_desk_run "$work/desk_later_loss" 420
check desk_later_loss 0 "" "first loss event frame 420 (jump of the tracked poses)" \
    --rules desk --prefix 200 "$work/desk" "$work/desk_later_loss"
copy_run "$work/desk" "$work/desk_earlier_jump"
move_poses "$work/desk_earlier_jump" 350 599 0.1
check desk_earlier_jump 1 "D2.loss" "first loss event frame 350 (jump of the tracked poses)" \
    --rules desk --prefix 200 "$work/desk" "$work/desk_earlier_jump"
copy_run "$work/desk" "$work/desk_earlier_failure"
fail_frame "$work/desk_earlier_failure" 380
check desk_earlier_failure 1 "D2.loss" "first loss event frame 380 (tracking failure)" \
    --rules desk --prefix 200 "$work/desk" "$work/desk_earlier_failure"
# A jump in the first pair is found although the evaluation needs 3 poses. Among the 199 pairs
# of D1 it also raises the RMSE of the RPE above 1.1 x baseline.
copy_run "$work/desk" "$work/desk_first_pair"
move_poses "$work/desk_first_pair" 1 599 0.08
check desk_first_pair 1 "D1.rpe1.translation D1.jumps D2.loss" "first loss event frame 1 (jump" \
    --rules desk --prefix 200 "$work/desk" "$work/desk_first_pair"
copy_run "$work/desk" "$work/desk_prefix_failure"
fail_frame "$work/desk_prefix_failure" 150
check desk_prefix_failure 1 "D1.failures D2.loss" "1 tracking failures in frames 0-199" \
    --rules desk --prefix 200 "$work/desk" "$work/desk_prefix_failure"
# The failure is outside of the default prefix of 130 frames
check desk_default_prefix 1 "D2.loss" "0 tracking failures in frames 0-129" \
    --rules desk "$work/desk" "$work/desk_prefix_failure"
# The prefix must end before the first loss event of the baseline: the jump to frame 400, or the
# failure of frame 150
check desk_prefix_before_loss 0 "" "0 tracking failures in frames 0-399" \
    --rules desk --prefix 400 "$work/desk" "$work/desk_copy"
check desk_prefix_reaches_jump 2 "" "--prefix 401 reaches the first loss event of the baseline at frame 400" \
    --rules desk --prefix 401 "$work/desk" "$work/desk_copy"
check desk_prefix_reaches_failure 2 "" "--prefix 200 reaches the first loss event of the baseline at frame 150" \
    --rules desk --prefix 200 "$work/desk_prefix_failure" "$work/desk"

# groundtruth rules: the baseline prints the model agreement with 5 decimals, the candidate with
# 8 significant digits
check groundtruth_identical 0 "" "RESULT PASS" --rules groundtruth "$work/groundtruth" "$work/groundtruth_8_digits"
check tracker_of_earlier_ground_truth_runs 0 "" "tracker gt, 600 frames" \
    --rules groundtruth "$work/groundtruth" "$work/groundtruth_8_digits"
copy_run "$work/groundtruth_8_digits" "$work/coverage"
change_agreement "$work/coverage" 7 3 -0.0015
check groundtruth_coverage 1 "agreement.coverage" "(frame 7)" --rules groundtruth "$work/groundtruth" "$work/coverage"
copy_run "$work/groundtruth_8_digits" "$work/depth"
change_agreement "$work/depth" 9 4 0.0006
check groundtruth_depth 1 "agreement.depth" "(frame 9)" --rules groundtruth "$work/groundtruth" "$work/depth"
copy_run "$work/groundtruth_8_digits" "$work/untracked"
fail_frame "$work/untracked" 11
check groundtruth_tracking 1 "tracking" "frame 11 is tracked in one run only" --rules groundtruth "$work/groundtruth" "$work/untracked"

# Invalid arguments and runs that can not be compared
check no_rules 2 "" "--rules is required" "$work/icp" "$work/icp_copy"
check wrong_mode 2 "" "is not a run with parameters.use_icp 0" --rules groundtruth "$work/icp" "$work/icp_copy"
copy_run "$work/icp" "$work/relocalization"
echo "relocalization yes" >> "$work/relocalization/summary.txt"
check relocalization 2 "" "is a run with --relocalization" --rules xyz "$work/icp" "$work/relocalization"
set_summary "$work/relocalization" relocalization no
check no_relocalization 0 "" "RESULT PASS" --rules xyz "$work/icp" "$work/relocalization"
copy_run "$work/icp" "$work/other_frame_set"
set_summary "$work/other_frame_set" frame_set.cksum 1
check other_frame_set 2 "" "the runs differ in frame_set.cksum" --rules xyz "$work/icp" "$work/other_frame_set"
# A parameter that only one of the runs records
copy_run "$work/icp" "$work/extra_parameter"
echo "parameters.depth_scale 5000" >> "$work/extra_parameter/summary.txt"
check extra_parameter 2 "" "the runs differ in parameters.depth_scale: '' and '5000'" --rules xyz "$work/icp" "$work/extra_parameter"
check missing_parameter 2 "" "the runs differ in parameters.depth_scale: '5000' and ''" --rules xyz "$work/extra_parameter" "$work/icp"
# --ignore-parameter: a parameter that the candidate no longer records, and one that differs
check ignored_missing_parameter 0 "" "INFO parameter depth_scale ignored: baseline 5000, candidate (not recorded)" \
    --rules xyz --ignore-parameter depth_scale "$work/extra_parameter" "$work/icp"
copy_run "$work/icp" "$work/other_volume"
set_summary "$work/other_volume" parameters.volume_res 512
check ignored_parameters 0 "" "INFO parameter volume_res ignored: baseline 256, candidate 512" \
    --rules xyz --ignore-parameter depth_scale --ignore-parameter volume_res "$work/extra_parameter" "$work/other_volume"
check ignored_parameters_listed 0 "" "INFO parameter depth_scale ignored: baseline 5000, candidate (not recorded)" \
    --rules xyz --ignore-parameter depth_scale --ignore-parameter volume_res "$work/extra_parameter" "$work/other_volume"
check ignored_other_parameter 2 "" "the runs differ in parameters.volume_res: '256' and '512'" \
    --rules xyz --ignore-parameter depth_scale "$work/extra_parameter" "$work/other_volume"
check ignored_unknown_parameter 2 "" "--ignore-parameter fx: neither run records parameters.fx" \
    --rules xyz --ignore-parameter fx "$work/icp" "$work/icp_copy"
check ignored_prefixed_name 2 "" "--ignore-parameter takes the name of a parameter without 'parameters.'" \
    --rules xyz --ignore-parameter parameters.volume_res "$work/icp" "$work/other_volume"
copy_run "$work/icp" "$work/missing_pose"
awk '/^#/ || ++n < 600 { print }' "$work/icp/trajectory.txt" > "$work/missing_pose/trajectory.txt"
check missing_pose 2 "" "does not have one pose for each of the 600 frames" --rules xyz "$work/icp" "$work/missing_pose"

# Without --build-dir, kinfu_evaluate_trajectory is taken from build/release of the working
# directory, the build directory of the release preset
mkdir -p "$work/default_build_dir/build/release/tools"
evaluate=$(cd "$build_dir/tools" && pwd)/kinfu_evaluate_trajectory
run_compare() {
    (cd "$work/default_build_dir" && sh "$compare" --data-dir "$work/data" "$@")
}
check default_build_dir_missing 2 "" "build/release/tools/kinfu_evaluate_trajectory not found" \
    --rules xyz "$work/icp" "$work/icp_copy"
ln -s "$evaluate" "$work/default_build_dir/build/release/tools/kinfu_evaluate_trajectory"
check default_build_dir 0 "" "RESULT PASS" --rules xyz "$work/icp" "$work/icp_copy"

if [ "$errors" -ne 0 ]; then
    echo "$errors checks failed"
    exit 1
fi
echo "all checks passed"
