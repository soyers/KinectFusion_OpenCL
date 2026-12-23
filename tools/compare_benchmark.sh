#!/bin/sh
# Compares a benchmark run with a baseline run by the acceptance rules of docs/benchmarks.md and
# prints PASS or FAIL for every rule and the overall result.
#
#   tools/compare_benchmark.sh --rules <rule set> [options] <baseline dir> <candidate dir>
#
#   <baseline dir>   output directory of tools/benchmark.sh, e.g. docs/benchmarks/baseline/fr1_xyz_icp
#   <candidate dir>  output directory of tools/benchmark.sh of the run to judge, on the same frame
#                    set with the same parameters (see --ignore-parameter)
#
# Rule sets:
#   xyz          ICP runs on a frame set that the baseline tracks completely (fr1/xyz): ATE and
#                RPE (1 frame) RMSE by the common acceptance rule, RPE (1 frame) p99, no tracking
#                failure, no jump in the trajectory of the tracked frames
#   desk         ICP runs on a frame set on which the baseline loses the camera (fr1/desk): the
#                xyz rules on the first frames (D1), the first loss event not earlier than in the
#                baseline (D2); the numbers of the whole run are reported, not judged (D3)
#   groundtruth  runs with the ground truth poses: the model agreement of every frame (D4)
#
# Options:
#   --rules xyz|desk|groundtruth  the rule set (required)
#   --prefix <n>                  frames of the prefix gate D1 of the desk rules (default: 130);
#                                 they must end before the first loss event of the baseline
#   --data-dir <dir>              directory of the extracted sequences: the ground truth is read
#                                 from <dir>/<dataset of summary.txt>/groundtruth.txt (default: data)
#   --build-dir <dir>             build directory of kinfu_evaluate_trajectory (default:
#                                 build/release, that of the release preset)
#   --ignore-parameter <name>     do not require parameters.<name> of summary.txt to be the same in
#                                 both runs, e.g. a parameter that a later revision no longer has;
#                                 its values are printed. Repeatable.
#
# Only trajectory.txt, frames.csv and summary.txt of the runs are read, the model agreement in
# any number format. The exit code is 0 if every rule passes, 1 if a rule fails and 2 for
# invalid arguments or inputs.
set -eu
# Numbers are parsed and printed with a decimal point
export LC_ALL=C

# Prints the header comment of this script
usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

invalid() {
    echo "$1" >&2
    usage >&2
    exit 2
}

input_error() {
    echo "Error: $1" >&2
    exit 2
}

# Called with the remaining arguments, starting with an option that takes a value
need_value() {
    [ $# -ge 2 ] || invalid "$1 needs a value"
}

# The limits of the rules, see docs/benchmarks.md
ATE_FACTOR=1.1          # ATE RMSE <= max(ATE_FACTOR x baseline, baseline + ATE_MARGIN_M)
ATE_MARGIN_M=0.003
RPE_FACTOR=1.1          # RPE (1 frame) RMSE and p99 <= RPE_FACTOR x baseline
JUMP_TRANSLATION_M=0.05 # every pair of consecutive tracked frames: RPE <= these limits
JUMP_ROTATION_DEG=5
COVERAGE_TOLERANCE=1e-3 # model agreement of every frame within these differences
DEPTH_TOLERANCE_M=5e-4

rules=
prefix=130
data_dir=data
build_dir=build/release
ignored=
while [ $# -gt 0 ]; do
    case "$1" in
        --rules) need_value "$@"; rules=$2; shift 2 ;;
        --prefix) need_value "$@"; prefix=$2; shift 2 ;;
        --data-dir) need_value "$@"; data_dir=$2; shift 2 ;;
        --build-dir) need_value "$@"; build_dir=$2; shift 2 ;;
        --ignore-parameter)
            need_value "$@"
            case "$2" in
                ''|*[!A-Za-z0-9_]*) invalid "--ignore-parameter takes the name of a parameter without 'parameters.', e.g. volume_res" ;;
            esac
            ignored="$ignored $2"
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) invalid "Unknown option $1" ;;
        *) break ;;
    esac
done
[ $# -eq 2 ] || invalid "Expected <baseline dir> <candidate dir>"
baseline=$1
candidate=$2
case "$rules" in
    xyz|desk) expected_use_icp=1 ;;
    groundtruth) expected_use_icp=0 ;;
    '') invalid "--rules is required" ;;
    *) invalid "Unknown rule set '$rules'" ;;
esac
case "$prefix" in
    ''|*[!0-9]*) invalid "--prefix must be a number" ;;
esac
[ "$prefix" -ge 3 ] || invalid "--prefix must be at least 3, the evaluation needs 3 poses"

# The value of a key of summary.txt
summary_value() {
    awk -v key="$2" '$1 == key { sub(/^[^ ]+ ?/, ""); print; exit }' "$1/summary.txt"
}

# The value of a key of summary.txt, "(not recorded)" if the run does not record the key
recorded_value() {
    awk -v key="$2" '$1 == key { sub(/^[^ ]+ ?/, ""); print; found = 1; exit }
                     END { if (!found) print "(not recorded)" }' "$1/summary.txt"
}

# The source of the camera poses of a run (see tools/benchmark.sh --tracker). The runs recorded
# before the ICP of the pipeline record only parameters.use_icp, their ICP was that of OpenCV.
tracker_of() {
    tracker=$(summary_value "$1" tracker)
    if [ -z "$tracker" ]; then
        case "$(summary_value "$1" parameters.use_icp)" in
            0) tracker=gt ;;
            1) tracker=cpu ;;
        esac
    fi
    echo "$tracker"
}

# The number of poses in trajectory.txt; blank lines and comments are skipped like in
# kinfu_evaluate_trajectory
pose_count() {
    awk '/^[ \t]*(#|$)/ { next } { n++ } END { print n + 0 }' "$1/trajectory.txt"
}

# Checks the outputs of a run: frames.csv has one line per frame in order, trajectory.txt one
# pose per frame, and the run used the mode of the rule set. A run in which a frame has no pose, as a
# frame before the placement of the volume or in a discarded placement has none (see the README), is
# an input error: poses() below pairs the lines of frames.csv with those of trajectory.txt by their
# index, which is only right if every frame has a pose, so such a run cannot be compared.
check_run() {
    for file in summary.txt frames.csv trajectory.txt; do
        [ -f "$1/$file" ] || input_error "$1/$file not found"
    done
    awk -F, 'NR == 1 { if ($1 != "frame" || $2 != "tracked" || $3 != "coverage" || $4 != "mean_abs_depth_diff_m") exit 1; next }
             $1 != NR - 2 || ($2 != 0 && $2 != 1) { exit 1 }' "$1/frames.csv" ||
        input_error "$1/frames.csv is not a per-frame CSV of tools/benchmark.sh"
    frames=$(awk 'END { print NR - 1 }' "$1/frames.csv")
    [ "$frames" -eq "$(pose_count "$1")" ] || input_error "$1: trajectory.txt does not have one pose for each of the $frames frames"
    [ "$(summary_value "$1" parameters.use_icp)" = "$expected_use_icp" ] ||
        input_error "$1 is not a run with parameters.use_icp $expected_use_icp, as the rules '$rules' expect"
    # A frame whose camera the search found counts as tracked. The earlier runs, which do not record it, had
    # no search.
    [ "$(summary_value "$1" relocalization)" != yes ] ||
        input_error "$1 is a run with --relocalization, which hides failures of the tracking from the rules"
}
check_run "$baseline"
check_run "$candidate"

# Runs are only comparable on the same frames with the same parameters. A parameter that only one
# run records is a difference too, so that a parameter that a run does not record is never assumed.
# Only the parameters named by --ignore-parameter are exempt; their values are reported instead.
parameters=$(awk '$1 ~ /^parameters\./ && !seen[$1]++ { print $1 }' "$baseline/summary.txt" "$candidate/summary.txt")
for name in $ignored; do
    echo "$parameters" | grep -q -x -F "parameters.$name" ||
        input_error "--ignore-parameter $name: neither run records parameters.$name"
done
# Whether --ignore-parameter names the key $1 of summary.txt
is_ignored() {
    for name in $ignored; do
        [ "$1" != "parameters.$name" ] || return 0
    done
    return 1
}
ignored_info=
for key in dataset frame_set.cksum $parameters; do
    if is_ignored "$key"; then
        ignored_info="${ignored_info}INFO parameter ${key#parameters.} ignored: baseline $(recorded_value "$baseline" "$key"), candidate $(recorded_value "$candidate" "$key")
"
    elif [ "$(summary_value "$baseline" "$key")" != "$(summary_value "$candidate" "$key")" ]; then
        input_error "the runs differ in $key: '$(summary_value "$baseline" "$key")' and '$(summary_value "$candidate" "$key")'"
    fi
done
frames=$(awk 'END { print NR - 1 }' "$baseline/frames.csv")
[ "$frames" -eq "$(awk 'END { print NR - 1 }' "$candidate/frames.csv")" ] || input_error "the runs have different numbers of frames"

work=$(mktemp -d "${TMPDIR:-/tmp}/compare_benchmark.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT TERM HUP

echo "rules $rules"
for run in baseline candidate; do
    eval "dir=\$$run"
    echo "$run $dir (revision $(summary_value "$dir" revision), tracker $(tracker_of "$dir"), $frames frames)"
done
printf '%s' "$ignored_info"

# Metrics of both runs as "<run>.<name> <value>" lines, judged by the rules at the end
metrics=$work/metrics
: > "$metrics"

if [ "$rules" != groundtruth ]; then
    [ "$prefix" -le "$frames" ] || invalid "--prefix $prefix is larger than the $frames frames of the runs"
    evaluate_tool="$build_dir/tools/kinfu_evaluate_trajectory"
    [ -x "$evaluate_tool" ] || input_error "$evaluate_tool not found, build the project first"
    groundtruth="$data_dir/$(summary_value "$baseline" dataset)/groundtruth.txt"
    [ -f "$groundtruth" ] || input_error "$groundtruth not found, see --data-dir"
fi

# Evaluates the trajectory $1 against the ground truth and appends the metrics to the metrics
# file, prefixed with $2. A trajectory of less than 3 poses can not be evaluated, its metrics are
# left out and the rules that need them fail.
evaluate() {
    [ "$(awk 'END { print NR }' "$1")" -ge 3 ] || return 0
    "$evaluate_tool" "$groundtruth" "$1" > "$work/evaluation" 2> "$work/evaluation.err" ||
        { cat "$work/evaluation.err" >&2; input_error "kinfu_evaluate_trajectory failed on $1"; }
    sed "s/^/$2./" "$work/evaluation" >> "$metrics"
}

# Writes the poses of the first $3 frames of run $1 (0: all frames) to $2. With $4 = tracked
# only the poses of the frames whose tracking succeeded, and their frame numbers to $2.frames.
poses() {
    awk -F, -v limit="$3" -v selection="${4:-all}" -v out="$2" '
        FNR == NR { if (FNR > 1) tracked[$1] = $2; next }
        /^[ \t]*(#|$)/ { next }
        { frame = n++ }
        limit > 0 && frame >= limit { exit }
        selection == "all" || tracked[frame] == 1 { print > out; print frame > (out ".frames") }
    ' "$1/frames.csv" "$1/trajectory.txt"
    [ -f "$2" ] || : > "$2"
}

# Exit code 0 if a pair of consecutive poses among the first $2 poses of the trajectory $1
# exceeds the jump limits
jump_in_first() {
    head -n "$2" "$1" > "$work/head.txt"
    "$evaluate_tool" "$groundtruth" "$work/head.txt" > "$work/head.evaluation" 2> "$work/evaluation.err" ||
        { cat "$work/evaluation.err" >&2; input_error "kinfu_evaluate_trajectory failed on the first $2 poses of $1"; }
    awk -v translation="$JUMP_TRANSLATION_M" -v rotation="$JUMP_ROTATION_DEG" '
        $1 == "rpe.1frame.translation.max_m" { t = $2 }
        $1 == "rpe.1frame.rotation.max_deg" { r = $2 }
        END { exit !(t + 0 > translation + 0 || r + 0 > rotation + 0) }' "$work/head.evaluation"
}

# Prints the frame of the first jump in the tracked poses $1 (frame numbers in $1.frames): the
# later frame of the first pair of consecutive poses that exceeds the jump limits, "none" if
# there is none. kinfu_evaluate_trajectory reports the largest RPE (1 frame) of a trajectory,
# which can only grow with the number of poses, so the first jump is found by bisecting the
# number of poses. The evaluation needs at least 3 poses, so a jump in one of the first two
# pairs is reported at the second pose.
first_jump() {
    count=$(awk 'END { print NR }' "$1")
    if [ "$count" -lt 3 ] || ! jump_in_first "$1" "$count"; then
        echo none
        return
    fi
    # The first $high poses contain a jump, the first $low ones do not (or are too few to tell)
    low=2
    high=$count
    while [ $((high - low)) -gt 1 ]; do
        middle=$(((low + high) / 2))
        if jump_in_first "$1" "$middle"; then
            high=$middle
        else
            low=$middle
        fi
    done
    # The jump ends at pose number $high (counted from 1)
    [ "$high" -gt 3 ] || high=2
    sed -n "${high}p" "$1.frames"
}

case "$rules" in
    xyz)
        for run in baseline candidate; do
            eval "dir=\$$run"
            poses "$dir" "$work/$run.poses" 0
            evaluate "$work/$run.poses" "$run.all"
            poses "$dir" "$work/$run.tracked" 0 tracked
            evaluate "$work/$run.tracked" "$run.tracked"
            echo "$run.all.failures $(awk -F, 'NR > 1 && $2 == 0 { n++ } END { print n + 0 }' "$dir/frames.csv")" >> "$metrics"
        done
        ;;
    desk)
        last=$((prefix - 1))
        for run in baseline candidate; do
            eval "dir=\$$run"
            # D1 on the first frames, D3 on the whole run
            poses "$dir" "$work/$run.prefix" "$prefix"
            evaluate "$work/$run.prefix" "$run.prefix"
            poses "$dir" "$work/$run.prefix_tracked" "$prefix" tracked
            evaluate "$work/$run.prefix_tracked" "$run.prefix_tracked"
            echo "$run.prefix.failures $(awk -F, -v last="$last" 'NR > 1 && $1 <= last && $2 == 0 { n++ } END { print n + 0 }' "$dir/frames.csv")" >> "$metrics"
            poses "$dir" "$work/$run.poses" 0
            evaluate "$work/$run.poses" "$run.all"
            echo "$run.all.failures $(awk -F, 'NR > 1 && $2 == 0 { n++ } END { print n + 0 }' "$dir/frames.csv")" >> "$metrics"
            awk -F, -v run="$run" 'NR > 1 && $3 != "" { n++; coverage += $3; depth += $4 }
                END { print run ".all.agreement_frames " n + 0
                      print run ".all.coverage_mean " (n ? coverage / n : "nan")
                      print run ".all.depth_difference_mean_m " (n ? depth / n : "nan") }' "$dir/frames.csv" >> "$metrics"
            # D2: the first tracking failure and the first jump of the tracked poses
            echo "$run.loss.failure $(awk -F, 'NR > 1 && $2 == 0 { print $1; found = 1; exit } END { if (!found) print "none" }' "$dir/frames.csv")" >> "$metrics"
            poses "$dir" "$work/$run.tracked" 0 tracked
            echo "$run.loss.jump $(first_jump "$work/$run.tracked")" >> "$metrics"
        done
        # D1 requires no failure and no jump, so a prefix that reaches the first loss event of the
        # baseline would fail the baseline against itself
        baseline_loss=$(awk '$1 == "baseline.loss.failure" { f = $2 } $1 == "baseline.loss.jump" { j = $2 }
            END { print ((j == "none" || (f != "none" && f + 0 <= j + 0)) ? f : j) }' "$metrics")
        if [ "$baseline_loss" != none ] && [ "$baseline_loss" -lt "$prefix" ]; then
            input_error "--prefix $prefix reaches the first loss event of the baseline at frame $baseline_loss, D1 must end before it (--prefix $baseline_loss at most)"
        fi
        ;;
    groundtruth)
        # The largest differences of the model agreement of a frame and the frame they occur in
        awk -F, 'FNR == 1 { next }
                 FNR == NR { tracked[$1] = $2; coverage[$1] = $3; depth[$1] = $4; next }
                 $2 != tracked[$1] { if (mismatch == "") mismatch = $1; next }
                 $3 == "" { next }
                 { c = $3 - coverage[$1]; if (c < 0) c = -c
                   d = $4 - depth[$1]; if (d < 0) d = -d
                   if (frame_c == "" || c > max_c) { max_c = c; frame_c = $1 }
                   if (frame_d == "" || d > max_d) { max_d = d; frame_d = $1 }
                   n++ }
                 END { print "agreement.tracking_mismatch " (mismatch == "" ? "none" : mismatch)
                       print "agreement.frames " n + 0
                       print "agreement.coverage_difference " (n ? max_c : "nan")
                       print "agreement.coverage_frame " (n ? frame_c : "none")
                       print "agreement.depth_difference_m " (n ? max_d : "nan")
                       print "agreement.depth_frame " (n ? frame_d : "none") }' \
            "$baseline/frames.csv" "$candidate/frames.csv" >> "$metrics"
        ;;
esac

# Judges the metrics by the rules and prints one line per rule and the result
awk -v rules="$rules" -v prefix="$prefix" -v ate_factor="$ATE_FACTOR" -v ate_margin="$ATE_MARGIN_M" \
    -v rpe_factor="$RPE_FACTOR" -v jump_translation="$JUMP_TRANSLATION_M" -v jump_rotation="$JUMP_ROTATION_DEG" \
    -v coverage_tolerance="$COVERAGE_TOLERANCE" -v depth_tolerance="$DEPTH_TOLERANCE_M" '
    function number(x) { return x ~ /^[-+]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][-+]?[0-9]+)?$/ }
    function mm(x) { return number(x) ? sprintf("%.4g mm", x * 1000) : "n/a" }
    function deg(x) { return number(x) ? sprintf("%.4g deg", x) : "n/a" }
    function result(rule, ok, text) {
        printf "%s %s: %s\n", ok ? "PASS" : "FAIL", rule, text
        if (!ok) failures++
    }
    # The candidate value of a metric must not exceed the limit computed from the baseline value
    function limited(rule, scope, key, description, unit,    b, c, limit, ok) {
        b = m["baseline." scope "." key]; c = m["candidate." scope "." key]
        if (key == "ate.rmse_m")
            limit = (ate_factor * b > b + ate_margin) ? ate_factor * b : b + ate_margin
        else
            limit = rpe_factor * b
        ok = number(b) && number(c) && c + 0 <= limit
        result(rule, ok, description " " (unit == "m" ? mm(c) : deg(c)) ", limit " (unit == "m" ? mm(limit) : deg(limit)) \
               " (baseline " (unit == "m" ? mm(b) : deg(b)) ")")
    }
    # The tracking rules of the xyz rule set on the poses of scope, with the given rule prefix
    function tracking(rule, scope, frames,    tracked, t, r) {
        result(rule "failures", m["candidate." scope ".failures"] == 0,
               m["candidate." scope ".failures"] " tracking failures" frames " (baseline " m["baseline." scope ".failures"] ")")
        limited(rule "ate", scope, "ate.rmse_m", "ATE RMSE" frames, "m")
        limited(rule "rpe1.translation", scope, "rpe.1frame.translation.rmse_m", "RPE (1 frame) translation RMSE" frames, "m")
        limited(rule "rpe1.rotation", scope, "rpe.1frame.rotation.rmse_deg", "RPE (1 frame) rotation RMSE" frames, "deg")
        limited(rule "rpe1.translation.p99", scope, "rpe.1frame.translation.p99_m", "RPE (1 frame) translation p99" frames, "m")
        limited(rule "rpe1.rotation.p99", scope, "rpe.1frame.rotation.p99_deg", "RPE (1 frame) rotation p99" frames, "deg")
        tracked = scope == "all" ? "tracked" : "prefix_tracked"
        t = m["candidate." tracked ".rpe.1frame.translation.max_m"]
        r = m["candidate." tracked ".rpe.1frame.rotation.max_deg"]
        result(rule "jumps", number(t) && number(r) && t + 0 <= jump_translation && r + 0 <= jump_rotation,
               "largest RPE (1 frame) of the tracked frames" frames " " mm(t) ", " deg(r) ", limit " mm(jump_translation) ", " deg(jump_rotation))
    }
    # The first loss event of a run: "<frame> (<kind>)", the frame is "none" without loss
    function loss(run,    f, j) {
        f = m[run ".loss.failure"]; j = m[run ".loss.jump"]
        if (f == "none" && j == "none") { lossFrame = "none"; return "none" }
        if (j == "none" || (f != "none" && f + 0 <= j + 0)) { lossFrame = f; return "frame " f " (tracking failure)" }
        lossFrame = j; return "frame " j " (jump of the tracked poses)"
    }
    function report(run) {
        return run ": " m[run ".all.failures"] " tracking failures, ATE RMSE " mm(m[run ".all.ate.rmse_m"]) \
               ", RPE (1 frame) RMSE " mm(m[run ".all.rpe.1frame.translation.rmse_m"]) " / " deg(m[run ".all.rpe.1frame.rotation.rmse_deg"]) \
               ", mean coverage " (number(m[run ".all.coverage_mean"]) ? sprintf("%.4g", m[run ".all.coverage_mean"]) : "n/a") \
               " and mean absolute depth difference " \
               mm(m[run ".all.depth_difference_mean_m"]) " of " m[run ".all.agreement_frames"] " fused frames"
    }
    { key = $1; sub(/^[^ ]+ ?/, ""); m[key] = $0 }
    END {
        failures = 0
        if (rules == "xyz")
            tracking("", "all", "")
        else if (rules == "desk") {
            tracking("D1.", "prefix", " in frames 0-" (prefix - 1))
            baselineLoss = loss("baseline"); b = lossFrame
            candidateLoss = loss("candidate"); c = lossFrame
            result("D2.loss", b == "none" ? c == "none" : (c == "none" || c + 0 >= b + 0),
                   "first loss event " candidateLoss ", baseline " baselineLoss)
            print "INFO D3 " report("baseline")
            print "INFO D3 " report("candidate")
        } else {
            result("tracking", m["agreement.tracking_mismatch"] == "none" && m["agreement.frames"] > 0,
                   m["agreement.tracking_mismatch"] == "none" ? m["agreement.frames"] " frames with model agreement in both runs" \
                       : "frame " m["agreement.tracking_mismatch"] " is tracked in one run only")
            c = m["agreement.coverage_difference"]; d = m["agreement.depth_difference_m"]
            result("agreement.coverage", number(c) && c + 0 <= coverage_tolerance,
                   sprintf("largest coverage difference %.3g (frame %s), limit %g", c, m["agreement.coverage_frame"], coverage_tolerance))
            result("agreement.depth", number(d) && d + 0 <= depth_tolerance,
                   "largest difference of the mean absolute depth difference " sprintf("%.3g mm", d * 1000) \
                   " (frame " m["agreement.depth_frame"] "), limit " mm(depth_tolerance))
        }
        print "RESULT " (failures ? "FAIL (" failures " of the rules failed)" : "PASS")
        exit failures ? 1 : 0
    }' "$metrics"
