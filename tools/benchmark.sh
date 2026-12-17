#!/bin/sh
# Runs kinect_fusion on a pinned frame set of a TUM RGB-D sequence with the fixed
# parameters of the benchmarks and evaluates the run (see docs/benchmarks.md).
#
#   tools/benchmark.sh [options] <dataset dir> <frame set> <output dir>
#
#   <dataset dir>  extracted sequence with its images and groundtruth.txt
#   <frame set>    association file of the frames, e.g. docs/benchmarks/associations/fr1_xyz.txt
#   <output dir>   receives log.txt, trajectory.txt, frames.csv and summary.txt
#
# Options:
#   --build-dir <dir>   build directory of the executable and the evaluation tool
#                       (default: build/release, that of the release preset)
#   --use-icp 0|1       1 tracks the camera with ICP, 0 uses the ground truth poses (default: 1)
#   --max-frames <n>    process only the first n frames, for smoke runs
#   --revision <rev>    revision of the source tree, recorded in the summary
#                       (default: $KINFU_REVISION, e.g. KINFU_REVISION=$(git describe --always --dirty))
#   --baseline          record a baseline: refuses an unknown revision or one marked "-dirty",
#                       --max-frames and a build type other than Release. Local changes are only
#                       recognized by the "-dirty" suffix of git describe --dirty, a plain commit
#                       hash is not checked.
set -eu
# Numbers are parsed, sorted and printed with a decimal point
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

# Called with the remaining arguments, starting with an option that takes a value
need_value() {
    [ $# -ge 2 ] || invalid "$1 needs a value"
}

# Frames excluded from the timing statistics: the first frames include the OpenCL program
# setup and cold caches
WARMUP_FRAMES=10

build_dir=build/release
use_icp=1
max_frames=0
revision="${KINFU_REVISION:-unknown}"
baseline=no
while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir) need_value "$@"; build_dir=$2; shift 2 ;;
        --use-icp) need_value "$@"; use_icp=$2; shift 2 ;;
        --max-frames) need_value "$@"; max_frames=$2; shift 2 ;;
        --revision) need_value "$@"; revision=$2; shift 2 ;;
        --baseline) baseline=yes; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) invalid "Unknown option $1" ;;
        *) break ;;
    esac
done
[ $# -eq 3 ] || invalid "Expected <dataset dir> <frame set> <output dir>"
dataset=$1
frame_set=$2
output=$3

case "$use_icp" in
    0|1) ;;
    *) invalid "--use-icp must be 0 or 1" ;;
esac
case "$max_frames" in
    ''|*[!0-9]*) invalid "--max-frames must be a number" ;;
esac
# The timings depend on the build type; empty if the build directory is not configured
build_type=$(sed -n 's/^CMAKE_BUILD_TYPE:[A-Z]*=//p' "$build_dir/CMakeCache.txt" 2> /dev/null || :)
if [ "$baseline" = yes ]; then
    case "$revision" in
        ''|unknown|*-dirty)
            echo "Refusing to record a baseline with the revision '$revision': pass the revision of a clean source tree" >&2
            exit 1 ;;
    esac
    if [ "$max_frames" -ne 0 ]; then
        echo "Refusing to record a baseline with --max-frames: a baseline covers the whole frame set" >&2
        exit 1
    fi
    if [ "$build_type" != Release ]; then
        echo "Refusing to record a baseline with the build type '$build_type' of $build_dir: build for Release" >&2
        exit 1
    fi
fi

executable="$build_dir/kinect_fusion"
evaluate="$build_dir/tools/kinfu_evaluate_trajectory"
for file in "$executable" "$evaluate"; do
    [ -x "$file" ] || { echo "$file not found, build the project first" >&2; exit 1; }
done
[ -f "$frame_set" ] || { echo "Frame set $frame_set not found" >&2; exit 1; }
[ -f "$dataset/groundtruth.txt" ] || { echo "$dataset/groundtruth.txt not found" >&2; exit 1; }
# A relative frame set would be looked up inside the dataset directory
case "$frame_set" in
    /*) frame_set_path=$frame_set ;;
    *) frame_set_path="$PWD/$frame_set" ;;
esac
mkdir -p "$output"

# The parameters are passed explicitly, so that changed defaults do not change the benchmark.
# The camera is that of the fr1 sequences of the frame sets.
fx=517.3
fy=516.5
cx=318.6
cy=255.3
depth_scale=5000
volume_res=256
volume_size=3
depth_min=0.01
depth_truncation=3
normal_deriv_trunc=0.3
tsdf_max_trunc=0.03
tsdf_min_trunc=0.03
tsdf_max_weight=128

echo "Running $executable on $frame_set" >&2
if ! "$executable" --headless --input "$dataset" --filename "$frame_set_path" --use-icp "$use_icp" \
        --max-frames "$max_frames" --fx "$fx" --fy "$fy" --cx "$cx" --cy "$cy" --depth-scale "$depth_scale" \
        --volume-res "$volume_res" --volume-size "$volume_size" --depth-min "$depth_min" \
        --depth-truncation "$depth_truncation" --normal-deriv-trunc "$normal_deriv_trunc" \
        --tsdf-max-trunc "$tsdf_max_trunc" --tsdf-min-trunc "$tsdf_min_trunc" \
        --tsdf-max-weight "$tsdf_max_weight" --slices-dir "" --trajectory "$output/trajectory.txt" \
        > "$output/log.txt" 2>&1; then
    tail -n 20 "$output/log.txt" >&2
    echo "The run failed, see $output/log.txt" >&2
    exit 1
fi

# One line per frame. The model agreement is printed before the "Frame:" line, the timings after it.
awk '
    BEGIN { print "frame,tracked,coverage,mean_abs_depth_diff_m,frame_ms,icp_ms,tsdf_integration_ms,raycast_ms" }
    function value(text) { sub(/^[^=]*=/, "", text); return text }
    function time(line) { sub(/^[^:]*: /, "", line); sub(/ms$/, "", line); return line }
    function flush() {
        if (frame != "")
            print frame "," tracked "," coverage "," depth "," frameTime "," icpTime "," tsdfTime "," raycastTime
        frame = tracked = frameTime = icpTime = tsdfTime = raycastTime = ""
    }
    /^Model agreement: skipped/ { flush(); coverage = depth = ""; next }
    /^Model agreement: / { flush(); coverage = value($3); depth = value($4); next }
    /^Frame: [0-9]+ / { frame = $2; tracked = ($3 == "integrated") ? 1 : 0; next }
    /^Frame time: / { frameTime = time($0); next }
    /^ICP time: / { icpTime = time($0); next }
    /^TSDF integration time: / { tsdfTime = time($0); next }
    /^Raycast time: / { raycastTime = time($0); next }
    END { flush() }
' "$output/log.txt" > "$output/frames.csv"

# Prints "<median> <p95>" of a column of frames.csv over the frames after the warm-up, the p95
# by the nearest rank method; "nan nan" if there are no such frames
timing() {
    awk -F, -v column="$1" -v warmup="$WARMUP_FRAMES" 'NR > 1 && $1 >= warmup && $column != "" { print $column }' \
            "$output/frames.csv" |
        sort -n |
        awk '{ v[NR] = $1 }
             END {
                 if (NR == 0) { print "nan nan"; exit }
                 median = NR % 2 ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2
                 print median, v[int((95 * NR + 99) / 100)]
             }'
}

# The value of a "<prefix>: <value>" line of the log
log_value() {
    sed -n "s/^$1: //p" "$output/log.txt" | head -n 1
}

{
    echo "revision $revision"
    echo "baseline $baseline"
    echo "date $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "build.type $build_type"
    echo "host.cpus $(nproc)"
    echo "host.cpu_max $(cat /sys/fs/cgroup/cpu.max 2> /dev/null)"
    echo "env.POCL_CPU_MAX_CU_NUM ${POCL_CPU_MAX_CU_NUM:-}"
    echo "dataset $(basename "$dataset")"
    echo "frame_set $frame_set"
    echo "frame_set.cksum $(cksum < "$frame_set" | awk '{ print $1 }')"
    echo "opencl.platform $(log_value 'OpenCL platform')"
    echo "opencl.platform_version $(log_value 'OpenCL platform version')"
    echo "opencl.device $(log_value 'OpenCL device')"
    echo "opencl.device_version $(log_value 'OpenCL device version')"
    echo "opencl.driver_version $(log_value 'OpenCL driver version')"
    echo "parameters.use_icp $use_icp"
    echo "parameters.max_frames $max_frames"
    echo "parameters.fx $fx"
    echo "parameters.fy $fy"
    echo "parameters.cx $cx"
    echo "parameters.cy $cy"
    echo "parameters.depth_scale $depth_scale"
    echo "parameters.volume_res $volume_res"
    echo "parameters.volume_size_m $volume_size"
    echo "parameters.depth_min_m $depth_min"
    echo "parameters.depth_truncation_m $depth_truncation"
    echo "parameters.normal_deriv_trunc_m $normal_deriv_trunc"
    echo "parameters.tsdf_max_trunc_m $tsdf_max_trunc"
    echo "parameters.tsdf_min_trunc_m $tsdf_min_trunc"
    echo "parameters.tsdf_max_weight $tsdf_max_weight"
    echo "frames.processed $(awk 'END { print NR - 1 }' "$output/frames.csv")"
    echo "frames.tracking_failures $(awk -F, 'NR > 1 && $2 == 0 { n++ } END { print n + 0 }' "$output/frames.csv")"
    "$evaluate" "$dataset/groundtruth.txt" "$output/trajectory.txt"
    echo "timing.frames $(awk -F, -v warmup="$WARMUP_FRAMES" 'NR > 1 && $1 >= warmup { n++ } END { print n + 0 }' "$output/frames.csv")"
    for stage in frame:5 icp:6 tsdf_integration:7 raycast:8; do
        timing "${stage#*:}" | {
            read -r median p95
            echo "timing.${stage%:*}.median_ms $median"
            echo "timing.${stage%:*}.p95_ms $p95"
        }
    done
} > "$output/summary.txt"

cat "$output/summary.txt"
