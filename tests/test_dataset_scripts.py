#!/usr/bin/env python3
"""Tests of the dataset scripts in data/ (sequence names, association file and archive extraction)."""

import io
import os
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.dont_write_bytecode = True

import downloadFreiburg  # noqa: E402


def write(path, content):
    with open(path, "w") as f:
        f.write(content)


class DatasetTest(unittest.TestCase):
    def test_names_and_urls_of_sequences(self):
        self.assertEqual(downloadFreiburg.dataset(downloadFreiburg.DEFAULT_SEQUENCE),
                         ("rgbd_dataset_freiburg1_xyz",
                          "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"))
        self.assertEqual(downloadFreiburg.dataset("fr1/desk"),
                         ("rgbd_dataset_freiburg1_desk",
                          "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz"))
        self.assertEqual(downloadFreiburg.dataset("fr1/room")[0],
                         "rgbd_dataset_freiburg1_room")
        self.assertEqual(downloadFreiburg.dataset("fr2/xyz"),
                         ("rgbd_dataset_freiburg2_xyz",
                          "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_xyz.tgz"))
        self.assertEqual(downloadFreiburg.dataset("fr3/long_office_household"),
                         ("rgbd_dataset_freiburg3_long_office_household",
                          "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/"
                          "rgbd_dataset_freiburg3_long_office_household.tgz"))

    def test_rejects_unknown_sequence_names(self):
        for sequence in ["", "xyz", "fr4/xyz", "freiburg1_xyz", "fr1/../xyz", "fr1/xyz/"]:
            with self.assertRaisesRegex(ValueError, "Unknown sequence", msg=sequence):
                downloadFreiburg.dataset(sequence)
            with self.assertRaisesRegex(ValueError, "Unknown sequence", msg=sequence):
                downloadFreiburg.command_line(sequence, "data")

    def test_command_line_gives_the_intrinsics_of_the_camera(self):
        # The fr1 camera is the default of the executable
        self.assertEqual(downloadFreiburg.command_line("fr1/desk", "data/rgbd_dataset_freiburg1_desk"),
                         ["--input", "data/rgbd_dataset_freiburg1_desk"])
        self.assertEqual(downloadFreiburg.command_line("fr2/xyz", "d"),
                         ["--input", "d", "--fx", "520.9", "--fy", "521.0", "--cx", "325.1", "--cy", "249.7"])
        self.assertEqual(downloadFreiburg.command_line("fr3/long_office_household", "d"),
                         ["--input", "d", "--fx", "535.4", "--fy", "539.2", "--cx", "320.1", "--cy", "247.6"])


class AssociationTest(unittest.TestCase):
    def test_writes_twelve_fields_per_associated_frame(self):
        with tempfile.TemporaryDirectory() as d:
            write(os.path.join(d, "groundtruth.txt"),
                  "# timestamp tx ty tz qx qy qz qw\n"
                  "1.000 0.1 0.2 0.3 0.0 0.0 0.0 1.0\n"
                  "1.100 0.4 0.5 0.6 0.0 0.0 0.7071 0.7071\n"
                  "5.000 9 9 9 0 0 0 1\n")
            write(os.path.join(d, "depth.txt"),
                  "# timestamp filename\n1.005 depth/a.png\n1.110 depth/b.png\n3.000 depth/c.png\n")
            write(os.path.join(d, "rgb.txt"),
                  "# timestamp filename\n1.001 rgb/a.png\n1.095 rgb/b.png\n")

            count = downloadFreiburg.write_association(d)
            self.assertEqual(count, 2)

            with open(os.path.join(d, downloadFreiburg.ASSOC_FILENAME)) as f:
                lines = [line.split() for line in f if line.strip()]
            self.assertEqual(len(lines), 2)
            for fields in lines:
                self.assertEqual(len(fields), 12)
            self.assertEqual(lines[0][1:8], ["0.1", "0.2", "0.3", "0.0", "0.0", "0.0", "1.0"])
            self.assertEqual(lines[0][9], "depth/a.png")
            self.assertEqual(lines[0][11], "rgb/a.png")
            self.assertEqual(lines[1][9], "depth/b.png")
            self.assertEqual(lines[1][11], "rgb/b.png")


class ExtractTest(unittest.TestCase):
    def make_archive(self, path, members):
        with tarfile.open(path, "w:gz") as tar:
            for name, data in members:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

    def test_extracts_regular_archive(self):
        with tempfile.TemporaryDirectory() as d:
            archive = os.path.join(d, "a.tgz")
            self.make_archive(archive, [("seq/rgb.txt", b"x")])
            target = os.path.join(d, "out")
            os.mkdir(target)
            downloadFreiburg.extract(archive, target)
            self.assertTrue(os.path.isfile(os.path.join(target, "seq", "rgb.txt")))

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            archive = os.path.join(d, "a.tgz")
            self.make_archive(archive, [("../escaped.txt", b"x")])
            target = os.path.join(d, "out")
            os.mkdir(target)
            with self.assertRaises(Exception):
                downloadFreiburg.extract(archive, target)
            self.assertFalse(os.path.exists(os.path.join(d, "escaped.txt")))


if __name__ == "__main__":
    unittest.main()
