#!/usr/bin/env python3
#Copyright (c) 2016, Sebastian Soyer
"""Downloads a sequence of the TUM RGB-D benchmark (default fr1/xyz) into data/ and writes the
association file rgbd_assoc_poses.txt that is read by kinect_fusion.

    downloadFreiburg.py [sequence]      e.g. fr1/desk, fr2/xyz

kinect_fusion defaults to the intrinsics of the fr1 camera. The script prints the command line for
the sequence, with the intrinsics of the fr2 and fr3 cameras as options. The depth images of every
camera have 5000 units per metre, the default of kinect_fusion.

Every line of the association file has the format
    <pose time> tx ty tz qx qy qz qw <depth time> <depth file> <color time> <color file>
"""

import argparse
import os
import re
import sys
import tarfile
import urllib.request

import associate

DATASET_BASE_URL = "https://cvg.cit.tum.de/rgbd/dataset/"
DEFAULT_SEQUENCE = "fr1/xyz"
ASSOC_FILENAME = "rgbd_assoc_poses.txt"
MAX_TIME_DIFFERENCE = 0.02
# The options of kinect_fusion for the intrinsics of the cameras, by the number of the camera in the
# name of a sequence. The depth images are registered to the color camera, whose intrinsics are
# listed at https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats; those of fr1 are the
# default of kinect_fusion. The same page recommends the ROS defaults (525, 525, 319.5, 239.5) for
# the registered images of all cameras; the calibrated intrinsics are used as for fr1, whose values
# the baselines were measured with. TUM scaled the depth images of every sequence by the depth
# correction of its camera before publishing them, so 5000 units per metre, the default of
# --depth-scale, applies to all of them.
CAMERA_OPTIONS = {
    "1": [],
    "2": ["--fx", "520.9", "--fy", "521.0", "--cx", "325.1", "--cy", "249.7"],
    "3": ["--fx", "535.4", "--fy", "539.2", "--cx", "320.1", "--cy", "247.6"],
}


def parse_sequence(sequence):
    """Returns the number of the camera and the scene of a sequence named as in the benchmark,
    e.g. fr1/desk -> ("1", "desk")."""
    match = re.fullmatch(r"fr([1-3])/(\w+)", sequence)
    if match is None:
        raise ValueError("Unknown sequence %r, expected a name like fr1/xyz" % sequence)
    return match.groups()


def dataset(sequence):
    """Returns the dataset name and the archive URL of a sequence named as in the benchmark,
    e.g. fr1/desk -> rgbd_dataset_freiburg1_desk."""
    camera, scene = parse_sequence(sequence)
    name = "rgbd_dataset_freiburg%s_%s" % (camera, scene)
    return name, "%sfreiburg%s/%s.tgz" % (DATASET_BASE_URL, camera, name)


def command_line(sequence, dataset_dir):
    """Returns the arguments of kinect_fusion for the sequence in dataset_dir: the folder and the
    intrinsics of its camera."""
    camera, _ = parse_sequence(sequence)
    return ["--input", dataset_dir] + CAMERA_OPTIONS[camera]


def reporthook(blocknum, blocksize, totalsize):
    """Displays the download progress."""
    downloaded = min(blocknum * blocksize, totalsize) if totalsize > 0 else blocknum * blocksize
    if totalsize > 0:
        percent = downloaded * 100 / totalsize
        sys.stdout.write("\r%.1f%% %d/%d" % (percent, downloaded, totalsize))
        if downloaded >= totalsize:
            sys.stdout.write("\n")
        sys.stdout.flush()
    else:
        sys.stderr.write("read %d\n" % (downloaded,))


def download(url, target):
    """Downloads to a temporary file first, so an interrupted download is not mistaken for a complete one."""
    print("Downloading benchmark dataset")
    partial = target + ".part"
    urllib.request.urlretrieve(url, partial, reporthook)
    os.replace(partial, target)


def extract(archive, target_dir):
    """Extracts the archive and refuses members that would be written outside of target_dir."""
    print("Extracting benchmark dataset")
    with tarfile.open(archive, "r:gz") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(target_dir, filter="data")
        else:
            root = os.path.realpath(target_dir)
            for member in tar.getmembers():
                path = os.path.realpath(os.path.join(target_dir, member.name))
                if os.path.commonpath([root, path]) != root or member.issym() or member.islnk():
                    raise RuntimeError("Unsafe path in archive: " + member.name)
            tar.extractall(target_dir)
    print("Done.")


def write_association(dataset_dir, output_name=ASSOC_FILENAME, max_difference=MAX_TIME_DIFFERENCE):
    """Associates ground truth poses with depth and color images and writes the association file.
    Returns the number of associated frames."""
    print("Associating timestamps")
    groundtruth = associate.read_file_list(os.path.join(dataset_dir, "groundtruth.txt"))
    depth = associate.read_file_list(os.path.join(dataset_dir, "depth.txt"))
    color = associate.read_file_list(os.path.join(dataset_dir, "rgb.txt"))

    # Match ground truth with depth: gtTime -> [tx, ty, tz, qx, qy, qz, qw, depthTime, depthFile]
    matches_depth = associate.associate(groundtruth, depth, 0.0, max_difference)
    matched_depth = {gt_time: groundtruth[gt_time] + [depth_time] + depth[depth_time]
                     for gt_time, depth_time in matches_depth}

    # Match the result with the color images
    matches_color = associate.associate(matched_depth, color, 0.0, max_difference)

    print("Writing assoc file")
    with open(os.path.join(dataset_dir, output_name), "w") as f:
        for gt_time, color_time in matches_color:
            values = matched_depth[gt_time]
            pose, depth_time, depth_file = values[0:7], values[7], values[8]
            f.write("%f %s %f %s %f %s\n" % (gt_time, " ".join(pose), depth_time, depth_file,
                                              color_time, color[color_time][0]))
    print("Done.")
    return len(matches_color)


def main():
    parser = argparse.ArgumentParser(description="Downloads a sequence of the TUM RGB-D benchmark into "
                                                 "data/ and writes its association file " + ASSOC_FILENAME + ".")
    parser.add_argument("sequence", nargs="?", default=DEFAULT_SEQUENCE,
                        help="sequence as named in the benchmark, e.g. fr1/desk (default: %(default)s)")
    args = parser.parse_args()
    try:
        name, url = dataset(args.sequence)
    except ValueError as e:
        parser.error(str(e))

    data_dir = os.path.dirname(os.path.abspath(__file__))
    archive = os.path.join(data_dir, name + ".tgz")
    if not os.path.exists(archive):
        download(url, archive)
    extract(archive, data_dir)
    dataset_dir = os.path.join(data_dir, name)
    write_association(dataset_dir)
    print("Reconstruct it with: ./build/release/kinect_fusion " + " ".join(command_line(args.sequence, dataset_dir)))
    print("By default the volume is a cube of 3 m centred on the surface of the first frame, and depths beyond "
          "3 m are ignored: scenes that reach farther, such as most fr2 sequences, need larger --volume-size "
          "and --depth-truncation.")


if __name__ == "__main__":
    main()
