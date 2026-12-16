#!/usr/bin/env python3
#Copyright (c) 2016, Sebastian Soyer
"""Downloads the TUM RGB-D fr1/xyz sequence and writes the association file
rgbd_assoc_poses.txt that is read by KinectFusion_OpenCL.

Every line of the association file has the format
    <pose time> tx ty tz qx qy qz qw <depth time> <depth file> <color time> <color file>
"""

import os
import sys
import tarfile
import urllib.request

import associate

DATASET_NAME = "rgbd_dataset_freiburg1_xyz"
DATASET_URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/" + DATASET_NAME + ".tgz"
ASSOC_FILENAME = "rgbd_assoc_poses.txt"
MAX_TIME_DIFFERENCE = 0.02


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
    data_dir = os.path.dirname(os.path.abspath(__file__))
    archive = os.path.join(data_dir, DATASET_NAME + ".tgz")
    if not os.path.exists(archive):
        download(DATASET_URL, archive)
    extract(archive, data_dir)
    write_association(os.path.join(data_dir, DATASET_NAME))


if __name__ == "__main__":
    main()
