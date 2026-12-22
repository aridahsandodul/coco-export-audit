import json
import os
import random
import unittest

from coco_audit.geometry import (
    decode_counts,
    encode_counts,
    mask_extent,
    mask_pixels,
    mask_runs,
    polygon_area,
    polygon_extent,
    polygon_outline,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def read(*path):
    with open(os.path.join(FIXTURES, *path), encoding="utf-8") as handle:
        return json.load(handle)


class Polygons(unittest.TestCase):
    def test_area_does_not_depend_on_point_order(self):
        self.assertEqual(polygon_area([0, 0, 2, 0, 2, 2, 0, 2]), 4.0)
        self.assertEqual(polygon_area([0, 2, 2, 2, 2, 0, 0, 0]), 4.0)

    def test_area_and_outline_of_a_3_4_5_triangle(self):
        triangle = [0, 0, 4, 0, 0, 3]
        self.assertEqual(polygon_area(triangle), 6.0)
        self.assertEqual(polygon_outline(triangle), 12.0)

    def test_extent_covers_every_part(self):
        self.assertEqual(polygon_extent([[1, 2, 5, 2, 5, 4], [0, 9, 1, 9, 1, 10]]), (0, 2, 5, 8))


class RunLengthEncoding(unittest.TestCase):
    def test_round_trip(self):
        rng = random.Random(0)
        for _ in range(500):
            runs = [
                rng.choice([0, 1, 2, 15, 16, 31, 32, 1000, rng.randrange(10**6)])
                for _ in range(rng.randrange(1, 40))
            ]
            self.assertEqual(decode_counts(encode_counts(runs)), runs)

    def test_rejects_a_character_outside_the_alphabet(self):
        with self.assertRaises(ValueError):
            decode_counts("0!")

    def test_rejects_a_value_that_is_cut_off(self):
        # "P" is 48 + 0x20: a group that promises another group, and none follows.
        with self.assertRaises(ValueError):
            decode_counts("P")

    def test_reads_every_run_of_a_mask_small_enough_to_check(self):
        # A mask of 2**53 pixels is the largest checks.py decodes. A run that long takes 11
        # characters, the most allowed, and so does the fourth value here, stored as the
        # most negative difference two such runs can have, -2**53.
        self.assertEqual(len(encode_counts([2 ** 53])), 11)
        self.assertEqual(len(encode_counts([0, 2 ** 53, 0, 0])), 1 + 11 + 1 + 11)
        for runs in ([2 ** 53], [0, 2 ** 53, 0, 0]):
            self.assertEqual(decode_counts(encode_counts(runs)), runs)

    def test_rejects_a_value_longer_than_11_characters(self):
        # Without the limit, reading "Q" * 80000 + "0" takes about a third of a second,
        # and four times as long for each doubling.
        for text in (encode_counts([2 ** 54]), "Q" * 80000 + "0"):
            with self.assertRaises(ValueError) as caught:
                decode_counts(text)
            self.assertIn("longer than 11 characters", str(caught.exception))

    def test_mask_runs_accepts_lists_and_strings_only(self):
        self.assertEqual(mask_runs([0, 3, 2]), [0, 3, 2])
        self.assertEqual(mask_runs(encode_counts([0, 3, 2])), [0, 3, 2])
        for bad in ([1, -1], [True, 2], "0!", None, {"counts": [1]}):
            with self.assertRaises(ValueError):
                mask_runs(bad)


class MaskExtent(unittest.TestCase):
    """Masks 4 wide and 3 high. Pixel number p is at x = p // 3, y = p % 3."""

    def test_single_pixel(self):
        self.assertEqual(mask_extent([7, 1, 4], height=3), (2, 1, 1, 1))  # pixel 7: x=2, y=1

    def test_runs_go_down_columns(self):
        # The top row is pixels 0, 3, 6 and 9: four runs of one, three apart.
        self.assertEqual(mask_extent([0, 1, 2, 1, 2, 1, 2, 1, 2], height=3), (0, 0, 4, 1))

    def test_run_into_the_next_column_spans_every_row(self):
        # Pixels 2 (x=0, y=2) and 3 (x=1, y=0) form one run.
        self.assertEqual(mask_extent([2, 2, 8], height=3), (0, 0, 2, 3))

    def test_empty_mask(self):
        self.assertIsNone(mask_extent([12], height=3))
        self.assertEqual(mask_pixels([12]), 0)


class RealExports(unittest.TestCase):
    """CVAT's Datumaro export stores the task's three masks as compressed strings;
    its COCO export stores the same masks as plain lists of runs."""

    def test_compressed_and_plain_counts_agree(self):
        coco = read("fish_cvat", "instances_default.json")
        datumaro = read("fish_cvat", "default.json")
        plain = [a["segmentation"]["counts"] for a in coco["annotations"] if isinstance(a["segmentation"], dict)]
        compressed = [
            ann["rle"]["counts"] for item in datumaro["items"] for ann in item["annotations"] if ann["type"] == "mask"
        ]
        self.assertEqual((len(plain), len(compressed)), (3, 3))
        self.assertEqual(sorted(decode_counts(text) for text in compressed), sorted(plain))
        self.assertEqual(sorted(encode_counts(runs) for runs in plain), sorted(compressed))


if __name__ == "__main__":
    unittest.main()
