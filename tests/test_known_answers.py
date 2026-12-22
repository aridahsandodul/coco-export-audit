"""Known answers: defects already found by hand in the exports of the fish
annotation portfolio (github.com/aridahsandodul/fish-annotation-portfolio),
reproduced from copies of those exports in tests/fixtures.

Each test also checks that nothing else is reported, so the clean records in
the same files are the other half of the test.
"""
import contextlib
import errno
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
import warnings
import zipfile
from collections import Counter

from coco_audit.__main__ import main
from coco_audit.checks import audit
from coco_audit.crosscheck import crosscheck
from coco_audit.load import load_coco, load_datumaro

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
KEYPOINT_CATEGORIES = [
    (5, "fish_keypoint"), (6, "snout"), (7, "eye"), (8, "dorsal_origin"), (9, "pelvic_origin"), (10, "tail_fork")
]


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

    def test_files_macos_adds_to_a_zip_are_not_read(self):
        apple_double = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        " + b"\x00" * 64
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "macos.zip")
            with zipfile.ZipFile(path, "w") as archive:
                archive.write(CLEAN_COCO, "annotations/instances_default.json")
                archive.writestr("__MACOSX/annotations/._instances_default.json", apple_double)
                archive.writestr("annotations/._instances_default.json", apple_double)
            names = [part.name for part in load_coco([path])]
            self.assertEqual(names, ["macos.zip:annotations/instances_default.json"])

    def test_json_files_are_read_whatever_the_case_of_their_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "upper.zip")
            with zipfile.ZipFile(path, "w") as archive:
                archive.write(CLEAN_COCO, "ANN.JSON")
            self.assertEqual([part.name for part in load_coco([path])], ["upper.zip:ANN.JSON"])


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

            def zipped(members, compression=zipfile.ZIP_STORED):
                stored = io.BytesIO()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # the zip module warns about a repeated name
                    with zipfile.ZipFile(stored, "w", compression=compression) as archive:
                        for member, text in members:
                            archive.writestr(member, text)
                return bytearray(stored.getvalue())

            empty = '{"images": [], "annotations": [], "categories": []}'
            nested = write("nested.json", b'{"images": ' + b"[" * 100000 + b"]" * 100000 + b', "annotations": []}')
            cases = [
                (write("cut.json", b'{"images": ['), "not valid UTF-8 JSON"),
                (write("latin1.json", '{"images": [], "annotations": [], "info": "caf\xe9"}'.encode("latin-1")),
                 "not valid UTF-8 JSON"),
                (nested, "nested too deeply to read"),
            ]
            if hasattr(sys, "get_int_max_str_digits"):  # Pythons that refuse integers of over 4300 digits
                long_number = write("long.json", b'{"images": [], "annotations": [], "info": ' + b"9" * 5000 + b"}")
                cases.append((long_number, "cannot be read"))

            # A member whose data no longer matches its checksum.
            data = zipped([("a.json", empty)]).replace(b'"categories"', b'"categorieZ"')
            cases.append((write("crc.zip", data), "the zip cannot be read (a.json: BadZipFile: Bad CRC-32"))
            # A member name marked as UTF-8 that is not UTF-8.
            data = zipped([("ab.json", empty)])
            for signature, flags_at, name_at in ((b"PK\x03\x04", 6, 30), (b"PK\x01\x02", 8, 46)):
                at = data.find(signature)
                flags = int.from_bytes(data[at + flags_at:at + flags_at + 2], "little") | 0x800
                data[at + flags_at:at + flags_at + 2] = flags.to_bytes(2, "little")
                data[at + name_at:at + name_at + 7] = b"\xff\xfe.json"
            cases.append((write("name.zip", data), "the zip cannot be read (UnicodeDecodeError: "))
            # Two members of one name.
            data = zipped([("ann.json", empty), ("ann.json", empty)])
            cases.append((write("twice.zip", data), "the zip holds 2 files named 'ann.json'"))
            try:
                import lzma  # noqa: F401  (some Python builds have no LZMA)
            except ImportError:
                pass
            else:
                # An LZMA member with damaged properties, and one with a damaged stream.
                with open(CLEAN_COCO, encoding="utf-8") as handle:
                    data = zipped([("a.json", handle.read())], zipfile.ZIP_LZMA)
                start = data.find(b"PK\x03\x04") + 30 + len("a.json")
                properties, stream = bytearray(data), bytearray(data)
                properties[start + 4:start + 9] = b"\xff" * 5
                stream[start + 40:start + 60] = b"\x00" * 20
                cases.append((write("lzma1.zip", properties), "the zip cannot be read (a.json: LZMAError: "))
                cases.append((write("lzma2.zip", stream), "the zip cannot be read (a.json: "))
            for path, reason in cases:
                status, out, err = self.run_cli(path)
                self.assertEqual((status, out), (2, ""), path)
                self.assertTrue(err.startswith("error: ") and reason in err, err)

    def test_exit_2_when_reading_a_zip_fails_in_any_other_way(self):
        with unittest.mock.patch("zipfile.ZipFile.read", side_effect=MemoryError):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "coco.zip")
                with zipfile.ZipFile(path, "w") as archive:
                    archive.write(CLEAN_COCO, "coco.json")
                status, out, err = self.run_cli(path)
        self.assertEqual((status, out), (2, ""))
        self.assertTrue(err.startswith("error: ") and "the zip cannot be read (coco.json: MemoryError)" in err, err)

    def test_exit_2_when_a_file_is_given_twice_in_two_spellings(self):
        other_spelling = os.path.join(FIXTURES, "synthetic", os.pardir, "synthetic", "clean_coco.json")
        status, out, err = self.run_cli(CLEAN_COCO, other_spelling)
        self.assertEqual((status, out), (2, ""))
        self.assertTrue(err.startswith("error: ") and err.rstrip().endswith("given twice"), err)

    def test_output_closed_early_keeps_the_exit_status(self):
        # As when the report, about 290,000 bytes here, goes through head, which stops reading
        # after a few lines, or to a program that exits before reading any of it.
        with open(CLEAN_COCO, encoding="utf-8") as handle:
            coco = json.load(handle)
        coco["annotations"] = [dict(coco["annotations"][0], id=n, bbox=[10, 10, 0, 20]) for n in range(1, 3001)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "many.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(coco, handle)
            for size in (200, 0):
                with self.subTest(bytes_read=size):
                    self.assertEqual(self.read_then_close(path, size), (size, 1, b""))

    @staticmethod
    def read_then_close(path, size):
        """(bytes read, exit status, standard error) of a run on path whose output is closed
        after size bytes. A run still going after 60 seconds is stopped, so that a hang fails
        the test instead of holding up the suite; its status is then None."""
        command = [sys.executable, "-B", "-m", "coco_audit", path]
        process = subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stopped = []

        def stop():
            stopped.append(True)
            process.kill()

        watchdog = threading.Timer(60, stop)
        watchdog.start()
        try:
            head = process.stdout.read(size)
            process.stdout.close()
            err = process.stderr.read()
            process.stderr.close()
            status = process.wait()
        finally:
            watchdog.cancel()
        return len(head), None if stopped else status, err

    def test_failed_write_means_a_stopped_reader_only_on_a_pipe(self):
        # On Windows, a write to a pipe whose reader exited before reading anything fails with
        # EINVAL. The same error on a file is not a reader that stopped, and stays an error.
        class Output:
            def __init__(self, fd):
                self.fd = fd

            def write(self, text):
                raise OSError(errno.EINVAL, "Invalid argument")

            def flush(self):
                pass

            def fileno(self):
                return self.fd

        def run(fd):
            err = io.StringIO()
            with contextlib.redirect_stdout(Output(fd)), contextlib.redirect_stderr(err):
                return main([CVAT_COCO, "--datumaro", CVAT_DATUMARO]), err.getvalue()

        read_end, write_end = os.pipe()
        try:
            self.assertEqual(run(write_end), (1, ""))
        finally:
            os.close(read_end)
            os.close(write_end)
        with tempfile.TemporaryFile() as handle:
            status, err = run(handle.fileno())
        self.assertEqual(status, 3)
        self.assertIn("(OSError: [Errno 22] Invalid argument)", err)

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


class ReadmeExamples(unittest.TestCase):
    """The README's example runs give, byte for byte, the output and exit status it
    shows. The portfolio's zips are rebuilt from the fixtures, under the same zip and
    member names. Only the Roboflow zip holds other files, 5 images and 2 text files,
    which the tool does not read and the rebuilt zip leaves out."""

    PORTFOLIO = "../fish-annotation-portfolio/"
    ZIPS = {
        "CVAT exports/cvat_fish_run_2026-08-06_FINAL_COCO.zip": {"annotations/instances_default.json": CVAT_COCO},
        "CVAT exports/cvat_fish_run_2026-08-06_FINAL_DATUMARO.zip": {"annotations/default.json": CVAT_DATUMARO},
        "Roboflow export/aquaculture-fish-segmentation.v1i.coco-segmentation.zip": {
            "train/_annotations.coco.json": ROBOFLOW[0],
            "valid/_annotations.coco.json": ROBOFLOW[1],
        },
    }

    def test_examples(self):
        with open(os.path.join(REPO, "README.md"), encoding="utf-8") as handle:
            blocks = re.findall(r"^```text\n(.*?)^```$", handle.read(), flags=re.M | re.S)
        examples = [block.splitlines() for block in blocks if block.startswith("$ python -m coco_audit ")]
        self.assertEqual(len(examples), 2)
        with tempfile.TemporaryDirectory() as tmp:
            for name, members in self.ZIPS.items():
                path = os.path.join(tmp, *name.split("/"))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with zipfile.ZipFile(path, "w") as archive:
                    for member, source in members.items():
                        archive.write(source, member)
            for lines in examples:
                end = lines.index("$ echo $?")
                args = shlex.split(lines[0][len("$ python -m coco_audit "):])
                args = [os.path.join(tmp, arg[len(self.PORTFOLIO):]) if arg.startswith(self.PORTFOLIO) else arg
                        for arg in args]
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    status = main(args)
                self.assertEqual(out.getvalue(), "\n".join(lines[1:end]) + "\n", lines[0])
                self.assertEqual((status, err.getvalue()), (int(lines[end + 1]), ""), lines[0])


if __name__ == "__main__":
    unittest.main()
