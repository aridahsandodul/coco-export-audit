"""Known answers: defects already found by hand in the exports of the fish
annotation portfolio (github.com/aridahsandodul/fish-annotation-portfolio),
reproduced from copies of those exports in tests/fixtures.

Each test also checks that nothing else is reported, so the clean records in
the same files are the other half of the test.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
import zipfile
from collections import Counter

from coco_audit.__main__ import main
from coco_audit.checks import audit
from coco_audit.crosscheck import crosscheck
from coco_audit.load import load_coco, load_datumaro

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
CVAT_COCO = os.path.join(FIXTURES, "fish_cvat", "instances_default.json")
CVAT_DATUMARO = os.path.join(FIXTURES, "fish_cvat", "default.json")
ROBOFLOW = [os.path.join(FIXTURES, "fish_roboflow", split, "_annotations.coco.json") for split in ("train", "valid")]
CLEAN_COCO = os.path.join(FIXTURES, "synthetic", "clean_coco.json")
CLEAN_DATUMARO = os.path.join(FIXTURES, "synthetic", "clean_datumaro.json")

SHA256 = {
    "fish_cvat/instances_default.json": "19a3cd218dc05f946f1573fd737ae2b0fe8eabee4205be8bb1fee93147594842",
    "fish_cvat/default.json": "346eec2c379342ed96f8c5ec54136ff332976b2acc4a31142b2c4c6243806fbc",
    "fish_roboflow/train/_annotations.coco.json": "b55a0946df4520350afe5ba40f02abbc762b04b181fe84f484921c6dac265f05",
    "fish_roboflow/valid/_annotations.coco.json": "b4f24cd3236e8d4b97eca4e197db1eec01dcd88f7b9d51f60e3720840587b793",
}
KEYPOINT_CATEGORIES = [(5, "fish_keypoint"), (6, "snout"), (7, "eye"), (8, "dorsal_origin"), (9, "pelvic_origin"), (10, "tail_fork")]


def split_of(finding):
    """'train' or 'valid', from a part name such as .../train/_annotations.coco.json or x.zip:train/..."""
    return finding.part.replace("\\", "/").replace(":", "/").split("/")[-2]


class Fixtures(unittest.TestCase):
    def test_real_fixtures_are_byte_identical_to_the_published_exports(self):
        for name, digest in SHA256.items():
            with open(os.path.join(FIXTURES, *name.split("/")), "rb") as handle:
                self.assertEqual(hashlib.sha256(handle.read()).hexdigest(), digest, name)


class CvatSkeletonDrop(unittest.TestCase):
    """K1. CVAT's COCO export lost the two skeleton records on 07_keypoint and
    08_keypoint that its Datumaro export of the same task keeps, and still
    declares fish_keypoint and its five point categories."""

    def test_k1(self):
        findings, indexes = audit(load_coco([CVAT_COCO]))
        self.assertEqual(
            sorted((f.code, f.record) for f in findings),
            sorted(("unused-category", f"category {i} '{name}'") for i, name in KEYPOINT_CATEGORIES),
        )
        cross, summary = crosscheck(indexes, load_datumaro(CVAT_DATUMARO))
        self.assertEqual(
            [(f.code, f.record, f.message) for f in cross],
            [
                ("crosscheck-count", "07_keypoint", "fish_keypoint keypoints: 1 in Datumaro, 0 in COCO"),
                ("crosscheck-count", "08_keypoint", "fish_keypoint keypoints: 1 in Datumaro, 0 in COCO"),
            ],
        )
        self.assertEqual(summary, "10 images in both; 28 COCO and 30 Datumaro annotations compared")


class RoboflowPackage(unittest.TestCase):
    """K2 to K5: the defects of the Roboflow COCO export that live in its JSON."""

    @classmethod
    def setUpClass(cls):
        cls.findings, _ = audit(load_coco(ROBOFLOW))

    def of(self, code):
        return [f for f in self.findings if f.code == code]

    def test_nothing_else_is_reported(self):
        self.assertEqual(
            Counter(f.code for f in self.findings),
            Counter({"area-mismatch": 14, "renamed-file": 5, "unused-category": 1, "split-export": 1}),
        )

    def test_k2_deleted_class_still_declared(self):
        [finding] = self.of("unused-category")
        self.assertEqual(finding.record, "category 0 'aquaculture-fish-segmentation'")
        self.assertEqual(finding.message, "declared in 2 of 2 files; no annotation in any of them uses it")

    def test_k3_split_across_train_and_valid(self):
        [finding] = self.of("split-export")
        self.assertIn("has 4 images and 12 annotations", finding.message)
        self.assertIn("has 1 image and 2 annotations", finding.message)

    def test_k4_box_area_stored_as_segmentation_area(self):
        found = {(split_of(f), f.record) for f in self.of("area-mismatch")}
        expected = {("train", f"annotation {i}") for i in range(1, 13)} | {("valid", f"annotation {i}") for i in (1, 2)}
        self.assertEqual(found, expected)
        for finding in self.of("area-mismatch"):
            self.assertTrue(finding.message.endswith("the stored value is the box's width x height"), finding.message)

    def test_k5_file_names_rewritten(self):
        originals = sorted(f.message.rsplit("'", 2)[-2] for f in self.of("renamed-file"))
        self.assertEqual(
            originals,
            ["04_polygon.jpg", "05_polygon.jpg", "06_polygon.jpg", "09_segmentation.jpg", "10_segmentation.jpg"],
        )


class ZipInput(unittest.TestCase):
    """The same exports, packed the way the tools deliver them, give the same answers."""

    def test_zips(self):
        with tempfile.TemporaryDirectory() as tmp:
            roboflow = os.path.join(tmp, "roboflow.zip")
            with zipfile.ZipFile(roboflow, "w") as archive:
                for split, path in zip(("train", "valid"), ROBOFLOW):
                    archive.write(path, f"{split}/_annotations.coco.json")
                archive.writestr("README.roboflow.txt", "not JSON, so not read")
            coco = os.path.join(tmp, "coco.zip")
            with zipfile.ZipFile(coco, "w") as archive:
                archive.write(CVAT_COCO, "annotations/instances_default.json")
            datumaro = os.path.join(tmp, "datumaro.zip")
            with zipfile.ZipFile(datumaro, "w") as archive:
                archive.write(CVAT_DATUMARO, "annotations/default.json")

            def key(f):
                return (f.code, split_of(f) if f.part else "", f.record, "" if f.code == "split-export" else f.message)

            from_zip, _ = audit(load_coco([roboflow]))
            from_files, _ = audit(load_coco(ROBOFLOW))
            self.assertEqual(sorted(map(key, from_zip)), sorted(map(key, from_files)))

            def full(f):
                return (f.code, f.record, f.message)

            findings, indexes = audit(load_coco([coco]))
            cross, summary = crosscheck(indexes, load_datumaro(datumaro))
            file_findings, file_indexes = audit(load_coco([CVAT_COCO]))
            file_cross, file_summary = crosscheck(file_indexes, load_datumaro(CVAT_DATUMARO))
            self.assertEqual(sorted(map(full, findings)), sorted(map(full, file_findings)))
            self.assertEqual(list(map(full, cross)), list(map(full, file_cross)))
            self.assertEqual(summary, file_summary)
            self.assertEqual((len(findings), len(cross)), (6, 2))


class CommandLine(unittest.TestCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main(list(args))
        return status, out.getvalue(), err.getvalue()

    def test_exit_1_when_something_is_found(self):
        status, out, _ = self.run_cli(CVAT_COCO, "--datumaro", CVAT_DATUMARO)
        self.assertEqual(status, 1)
        self.assertTrue(out.rstrip().endswith("8 findings: 2 defects, 6 warnings."), out)

    def test_exit_0_on_the_clean_fixture(self):
        status, out, _ = self.run_cli(CLEAN_COCO, "--datumaro", CLEAN_DATUMARO)
        self.assertEqual(status, 0)
        self.assertTrue(out.rstrip().endswith("No findings."), out)

    def test_ignore(self):
        status, out, _ = self.run_cli(*ROBOFLOW, "--ignore", "area-mismatch,renamed-file,unused-category,split-export")
        self.assertEqual(status, 0)
        self.assertTrue(out.rstrip().endswith("No findings to show. 21 findings left out by --ignore."), out)

    def test_exit_2_when_an_input_cannot_be_used(self):
        cases = (
            [os.path.join(FIXTURES, "no-such-file.json")],
            [CLEAN_DATUMARO],  # a Datumaro file given as the COCO export
            [CLEAN_COCO, "--datumaro", CLEAN_COCO],  # and the other way round
            [CLEAN_COCO, CLEAN_COCO],
            [CLEAN_COCO, "--ignore", "no-such-code"],
        )
        for args in cases:
            status, out, err = self.run_cli(*args)
            self.assertEqual((status, out), (2, ""), args)
            self.assertTrue(err.startswith("error: "), err)

    def test_exit_2_when_a_file_cannot_be_read(self):
        with tempfile.TemporaryDirectory() as tmp:

            def write(name, data):
                path = os.path.join(tmp, name)
                with open(path, "wb") as handle:
                    handle.write(data)
                return path

            nested = write("nested.json", b'{"images": ' + b"[" * 100000 + b"]" * 100000 + b', "annotations": []}')
            cases = [(nested, "nested too deeply to read")]
            if hasattr(sys, "get_int_max_str_digits"):  # Pythons that refuse integers of over 4300 digits
                long_number = write("long.json", b'{"images": [], "annotations": [], "info": ' + b"9" * 5000 + b"}")
                cases.append((long_number, "cannot be read"))
            stored = io.BytesIO()
            with zipfile.ZipFile(stored, "w") as archive:
                archive.writestr("a.json", '{"images": [], "annotations": [], "categories": []}')
            broken_zip = write("broken.zip", stored.getvalue().replace(b'"categories"', b'"categorieZ"'))
            cases.append((broken_zip, "the zip cannot be read"))
            for path, reason in cases:
                status, out, err = self.run_cli(path)
                self.assertEqual((status, out), (2, ""), path)
                self.assertTrue(err.startswith("error: ") and reason in err, err)

    def test_exit_1_with_a_finding_for_a_number_too_large_to_use(self):
        with open(CLEAN_COCO, encoding="utf-8") as handle:
            coco = json.load(handle)
        coco["images"][0]["width"] = 10 ** 400  # larger than any floating-point number
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "huge.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(coco, handle)
            status, out, err = self.run_cli(path)
        self.assertEqual((status, err), (1, ""))
        self.assertIn("bad-value", out)
        self.assertTrue(out.rstrip().endswith("1 finding: 1 defect, 0 warnings."), out)

    def test_exit_3_when_the_tool_itself_fails(self):
        with unittest.mock.patch("coco_audit.__main__.audit", side_effect=RuntimeError("simulated bug")):
            status, out, err = self.run_cli(CLEAN_COCO)
        self.assertEqual((status, out), (3, ""))
        self.assertTrue(err.startswith("error: coco-export-audit failed (RuntimeError: simulated bug)."), err)


if __name__ == "__main__":
    unittest.main()
