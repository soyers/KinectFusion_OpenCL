#!/usr/bin/env python3
#Copyright (c) 2016, Sebastian Soyer
"""Downloads a fr1 sequence of the TUM RGB-D benchmark (default fr1/xyz) into data/ and writes the
association file rgbd_assoc_poses.txt that is read by KinectFusion_OpenCL.

    downloadFreiburg.py [sequence]      e.g. fr1/desk

KinectFusion_OpenCL uses the intrinsics of the fr1 camera, so the sequences of the fr2 and fr3
cameras are refused.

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


def dataset(sequence):
    """Returns the dataset name and the archive URL of a fr1 sequence named as in the benchmark,
    e.g. fr1/desk -> rgbd_dataset_freiburg1_desk."""
    match = re.fullmatch(r"fr([1-3])/(\w+)", sequence)
    if match is None:
        raise ValueError("Unknown sequence %r, expected a name like fr1/xyz" % sequence)
    camera, scene = match.groups()
    if camera != "1":
        raise ValueError("Unsupported sequence %r: KinectFusion_OpenCL uses the intrinsics of the fr1 camera, "
                         "sequences of the fr%s camera would be reconstructed with wrong intrinsics. "
                         "Use a fr1 sequence such as fr1/desk." % (sequence, camera))
    name = "rgbd_dataset_freiburg%s_%s" % (camera, scene)
    return name, "%sfreiburg%s/%s.tgz" % (DATASET_BASE_URL, camera, name)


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
                        help="fr1 sequence as named in the benchmark, e.g. fr1/desk (default: %(default)s)")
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
    write_association(os.path.join(data_dir, name))


if __name__ == "__main__":
    main()
