"""Every check, tested both ways on hand-made data.

The clean fixture has two 100x80 images. On a.jpg: a 30x20 box (annotation 1)
and a triangle with area 600 (annotation 2). On b.jpg: a 6-pixel mask
(annotation 3). The clean fixture must produce no findings; each test changes
one thing and expects exactly the findings that change should cause. A test
that changes two things checks that one defect neither hides nor invents another.
"""
import copy
import json
import os
import re
import unittest

from coco_audit.checks import CODES, audit
from coco_audit.crosscheck import crosscheck
from coco_audit.geometry import encode_counts
from coco_audit.load import Part

HERE = os.path.dirname(__file__)


def read(name):
    with open(os.path.join(HERE, "fixtures", "synthetic", name), encoding="utf-8") as handle:
        return json.load(handle)


class Base(unittest.TestCase):
    def setUp(self):
        self.coco = read("clean_coco.json")
        self.datumaro = read("clean_datumaro.json")

    def box(self):
        return self.coco["annotations"][0]

    def triangle(self):
        return self.coco["annotations"][1]

    def mask(self):
        return self.coco["annotations"][2]

    def audit(self, *docs):
        findings, _ = audit([Part(f"part{i}.json", doc) for i, doc in enumerate(docs or (self.coco,))])
        return findings

    def assertOnly(self, findings, *codes):
        self.assertEqual(sorted(f.code for f in findings), sorted(codes), "\n".join(map(str, findings)))


class CleanFixture(Base):
    def test_no_findings(self):
        findings, indexes = audit([Part("clean_coco.json", self.coco)])
        self.assertEqual(findings, [])
        cross, _ = crosscheck(indexes, [Part("clean_datumaro.json", self.datumaro)])
        self.assertEqual(cross, [])


class Structure(Base):
    def test_missing_key(self):
        del self.box()["area"]
        findings = self.audit()
        self.assertOnly(findings, "missing-key")
        self.assertEqual(findings[0].record, "annotation 1")

    def test_missing_section_also_breaks_every_reference(self):
        # The three bad-references are true: no category is declared at all.
        del self.coco["categories"]
        self.assertOnly(self.audit(), "missing-key", "bad-reference", "bad-reference", "bad-reference")

    def test_section_that_is_not_a_list(self):
        self.coco["categories"] = {}
        findings = self.audit()
        self.assertOnly(findings, "bad-value", "bad-reference", "bad-reference", "bad-reference")
        self.assertEqual(findings[0].message, "'categories' is an object, not a list")

    def test_record_that_is_not_an_object(self):
        self.coco["annotations"].append("annotation 4")
        findings = self.audit()
        self.assertOnly(findings, "bad-value")
        self.assertEqual((findings[0].record, findings[0].message), ("annotations[3]", "is a string, not an object"))

    def test_ids_that_are_not_ids(self):
        for value in (True, 1.0, None, [1]):
            self.setUp()
            self.box()["id"] = value
            findings = self.audit()
            self.assertOnly(findings, "bad-value")
            self.assertEqual(findings[0].record, "annotations[0]")

    def test_string_ids(self):
        for record in self.coco["images"] + self.coco["categories"] + self.coco["annotations"]:
            record["id"] = f"id-{record['id']}"
        for ann in self.coco["annotations"]:
            ann.update(image_id=f"id-{ann['image_id']}", category_id=f"id-{ann['category_id']}")
        findings, indexes = audit([Part("coco.json", self.coco)])
        self.assertEqual(findings, [])
        self.assertEqual(crosscheck(indexes, [Part("datumaro.json", self.datumaro)])[0], [])

    def test_id_with_a_decimal_point_is_read_as_that_number(self):
        # Image 1.0 is image 1: nothing points at an undeclared image, and the box on it
        # is still checked against its 100-pixel width.
        self.coco["images"][0]["id"] = 1.0
        self.box()["bbox"][0] = 75
        findings = self.audit()
        self.assertOnly(findings, "bad-value", "box-bounds")
        self.assertEqual(findings[0].message, "id 1.0 is not an integer or a string; it is read as 1")

    def test_references_with_a_decimal_point_are_read_as_that_number(self):
        # The box still uses category 1, its only annotation, and is still checked against image 1.
        self.box().update(image_id=1.0, category_id=1.0)
        self.box()["bbox"][0] = 75
        findings = self.audit()
        self.assertOnly(findings, "bad-value", "bad-value", "box-bounds")
        self.assertEqual(findings[0].message, "image_id 1.0 is not an integer or a string; it is read as 1")

    def test_id_with_a_decimal_point_can_repeat_another(self):
        self.coco["images"][1]["id"] = 1.0  # b.jpg now has a.jpg's id, and no image is image 2
        findings = self.audit()
        self.assertOnly(findings, "bad-value", "duplicate-id", "bad-reference")
        self.assertEqual(findings[1].record, "images[1]")

    def test_reference_that_is_not_an_id(self):
        self.box()["image_id"] = 1.5
        self.assertOnly(self.audit(), "bad-value")

    def test_boolean_reference_is_not_an_id(self):
        # True would equal category 1 if booleans counted as ids.
        self.box()["category_id"] = True
        self.assertOnly(self.audit(), "bad-value", "unused-category")

    def test_file_name_that_is_not_a_string(self):
        self.coco["images"][0]["file_name"] = 5
        self.assertOnly(self.audit(), "bad-value")

    def test_category_name_that_is_not_a_string(self):
        self.coco["categories"][0]["name"] = 5
        self.assertOnly(self.audit(), "bad-value")

    def test_bbox_that_is_not_four_numbers(self):
        self.box()["bbox"] = [10, 10, 30]
        self.assertOnly(self.audit(), "bad-value")

    def test_unusable_image_size_is_one_finding(self):
        # Nothing on a.jpg can be checked against the image's bounds, and nothing claims to leave them.
        self.coco["images"][0]["width"] = "100"
        self.assertOnly(self.audit(), "bad-value")

    def test_image_size_must_be_a_positive_whole_number(self):
        for value in (0, -100, 100.5, float("nan"), True):
            self.setUp()
            self.coco["images"][0]["width"] = value
            findings = self.audit()
            self.assertOnly(findings, "bad-value")
            self.assertEqual(findings[0].message, f"width {value!r} is not a positive whole number")
        self.setUp()
        self.coco["images"][0]["width"] = 100.0
        self.assertOnly(self.audit())

    def test_size_that_is_not_whole_is_reported_on_the_image_not_its_mask(self):
        self.coco["images"][1]["width"] = 100.5  # b.jpg, under the 100-pixel-wide mask
        findings = self.audit()
        self.assertOnly(findings, "bad-value")
        self.assertEqual(findings[0].record, "image 2")

    def test_width_is_checked_when_height_is_missing(self):
        self.coco["images"][0]["width"] = "abc"
        del self.coco["images"][0]["height"]
        findings = self.audit()
        self.assertOnly(findings, "missing-key", "bad-value")
        self.assertEqual(findings[1].message, "width 'abc' is not a positive whole number")

    def test_both_sizes_unusable_is_one_finding(self):
        self.coco["images"][0].update(width=0, height="80")
        findings = self.audit()
        self.assertOnly(findings, "bad-value")
        self.assertEqual(findings[0].message, "width 0 and height '80' are not positive whole numbers")

    def test_unusable_image_size_leaves_the_checks_that_need_no_size(self):
        self.coco["images"][0]["width"] = "100"
        self.box()["bbox"][2] = 0
        self.triangle()["segmentation"] = "50 20 90 20 50 50"
        self.assertOnly(self.audit(), "bad-value", "box-size", "bad-value")

    def test_image_missing_a_key_is_still_declared(self):
        del self.coco["images"][0]["height"]
        findings = self.audit()
        self.assertOnly(findings, "missing-key")
        self.assertEqual(findings[0].record, "image 1")

    def test_category_missing_its_name_is_still_declared(self):
        del self.coco["categories"][0]["name"]
        self.assertOnly(self.audit(), "missing-key")

    def test_duplicate_annotation_id(self):
        self.triangle()["id"] = 1
        findings = self.audit()
        self.assertOnly(findings, "duplicate-id")
        self.assertEqual(findings[0].record, "annotation 1 (annotations[1])")

    def test_duplicate_annotation_id_does_not_hide_other_defects(self):
        self.triangle()["id"] = 1
        self.box()["bbox"][2] = 0
        findings = self.audit()
        self.assertOnly(findings, "duplicate-id", "box-size")
        self.assertEqual(findings[1].record, "annotation 1 (annotations[0])")

    def test_duplicate_image_id(self):
        # Which image annotation 1 is on is unknown, so it is not checked against either
        # image's bounds: its box fits only the image declared second, then only the first.
        for size, box in ((300, [150, 150, 30, 20]), (50, [60, 10, 30, 20])):
            self.setUp()
            self.coco["images"].append({"id": 1, "file_name": "c.jpg", "width": size, "height": size})
            self.box()["bbox"] = box
            findings = self.audit()
            self.assertOnly(findings, "duplicate-id")
            self.assertEqual(findings[0].record, "image 1 (images[2])")

    def test_duplicate_category_id(self):
        self.coco["categories"].append({"id": 2, "name": "fish_other", "supercategory": ""})
        self.assertOnly(self.audit(), "duplicate-id")

    def test_duplicate_file_name(self):
        self.coco["images"][1]["file_name"] = "a.jpg"
        self.assertOnly(self.audit(), "duplicate-file-name")

    def test_undeclared_image(self):
        self.box()["image_id"] = 99
        self.assertOnly(self.audit(), "bad-reference")

    def test_undeclared_category_also_leaves_its_old_category_unused(self):
        self.triangle()["category_id"] = 99
        self.assertOnly(self.audit(), "bad-reference", "unused-category")

    def test_undeclared_category_does_not_hide_other_defects(self):
        self.box()["category_id"] = 99
        self.box()["bbox"][2] = 0
        self.assertOnly(self.audit(), "bad-reference", "unused-category", "box-size")


class Boxes(Base):
    def test_zero_or_negative_width_or_height(self):
        for position, value in ((2, 0), (3, 0), (2, -30), (3, -20)):
            self.setUp()
            self.box()["bbox"][position] = value
            self.assertOnly(self.audit(), "box-size")

    def test_each_edge_of_the_image(self):
        # The box is 30x20 at (10, 10) on a 100x80 image: left, top, right, bottom.
        for position, value in ((0, -1), (1, -1), (0, 71), (1, 61)):
            self.setUp()
            self.box()["bbox"][position] = value
            self.assertOnly(self.audit(), "box-bounds")

    def test_bounds_tolerance_at_each_edge(self):
        # Bounds allow 0.001 pixels for floating-point rounding: left, top, right, bottom.
        for position, inside, outside in (
            (0, -0.0009, -0.0011),
            (1, -0.0009, -0.0011),
            (0, 70.0009, 70.0011),
            (1, 60.0009, 60.0011),
        ):
            self.setUp()
            self.box()["bbox"][position] = inside
            self.assertOnly(self.audit())
            self.box()["bbox"][position] = outside
            self.assertOnly(self.audit(), "box-bounds")

    def test_box_value_that_is_not_finite_or_is_a_boolean(self):
        for value in (float("nan"), float("inf"), True):
            self.setUp()
            self.box()["bbox"][2] = value
            self.assertOnly(self.audit(), "bad-value")

    def test_area_allowance_edge(self):
        # A 30x20 box has a 100-pixel outline: allowance 0.5 * 100 + 1 = 51, above and below.
        for inside, outside in ((600 + 51, 600 + 52), (600 - 51, 600 - 52)):
            self.box()["area"] = inside
            self.assertOnly(self.audit())
            self.box()["area"] = outside
            self.assertOnly(self.audit(), "area-mismatch")

    def test_zero_area_on_a_small_box(self):
        # A 2x2 box has an allowance of 0.5 * 8 + 1 = 5, more than its area: the allowance alone would pass 0.
        self.box().update(bbox=[10, 10, 2, 2], area=4)
        self.assertOnly(self.audit())
        self.box()["area"] = 0
        self.assertOnly(self.audit(), "area-mismatch")

    def test_negative_area(self):
        self.box()["area"] = -1
        findings = self.audit()
        self.assertOnly(findings, "bad-value")
        self.assertEqual(findings[0].message, "area -1 is negative")

    def test_area_that_is_not_a_finite_number(self):
        for value in ("600", float("nan"), float("inf"), True, None):
            self.setUp()
            self.box()["area"] = value
            self.assertOnly(self.audit(), "bad-value")

    def test_keypoint_annotation_area_is_not_compared_with_its_box(self):
        self.box()["keypoints"] = [15, 15, 2]
        self.box()["area"] = 0
        self.assertOnly(self.audit())

    def test_keypoint_annotation_area_must_not_be_negative(self):
        self.box()["keypoints"] = [15, 15, 2]
        self.box()["area"] = -5
        self.assertOnly(self.audit(), "bad-value")


class Polygons(Base):
    def whole_image(self):
        """Replace the triangle with a rectangle over the whole 100x80 image; return its points."""
        self.triangle().update(segmentation=[[0, 0, 100, 0, 100, 80, 0, 80]], bbox=[0, 0, 100, 80], area=8000)
        return self.triangle()["segmentation"][0]

    def test_flat_list_instead_of_a_list_of_polygons_is_one_finding(self):
        self.triangle()["segmentation"] = [50, 20, 90, 20, 50, 50]
        self.assertOnly(self.audit(), "polygon-points")

    def test_too_few_points(self):
        self.triangle()["segmentation"] = [[50, 20, 90, 20]]
        findings = self.audit()
        self.assertOnly(findings, "polygon-points")
        self.assertEqual(findings[0].message, "polygon part 0 has 2 points; a polygon needs 3 or more")

    def test_odd_number_of_coordinates(self):
        for part in ([50, 20, 90, 20, 50], [50, 20, 90, 20, 50, 50, 70]):
            self.triangle()["segmentation"] = [part]
            findings = self.audit()
            self.assertOnly(findings, "polygon-points")
            self.assertEqual(findings[0].message, f"polygon part 0 has an odd number of coordinates ({len(part)})")

    def test_coordinate_that_is_not_a_finite_number(self):
        for value in ("90", float("nan"), float("inf"), True, None):
            self.setUp()
            self.triangle()["segmentation"] = [[50, 20, value, 20, 50, 50]]
            self.assertOnly(self.audit(), "polygon-points")

    def test_zero_area(self):
        self.triangle()["segmentation"] = [[50, 20, 70, 20, 90, 20]]
        self.assertOnly(self.audit(), "polygon-points")

    def test_malformed_box_does_not_hide_the_polygon_checks(self):
        self.triangle()["bbox"] = [50, 20, 40]
        self.triangle()["segmentation"] = [[50, 20, 90, 20]]
        self.assertOnly(self.audit(), "bad-value", "polygon-points")

    def test_point_outside_the_image(self):
        self.triangle().update(segmentation=[[50, 20, 110, 20, 50, 50]], bbox=[50, 20, 60, 30], area=900)
        self.assertOnly(self.audit(), "polygon-bounds")

    def test_bounds_tolerance_at_each_edge(self):
        # Bounds allow 0.001 pixels for floating-point rounding: left, top, right, bottom.
        for position, inside, outside in (
            (0, -0.0009, -0.0011),
            (1, -0.0009, -0.0011),
            (2, 100.0009, 100.0011),
            (5, 80.0009, 80.0011),
        ):
            self.setUp()
            points = self.whole_image()
            points[position] = inside
            self.assertOnly(self.audit())
            points[position] = outside
            self.assertOnly(self.audit(), "polygon-bounds")

    def test_part_that_cannot_be_read_leaves_the_bounds_of_the_others(self):
        # Part 1 cannot be read; part 0 still has a point at x = 120, outside the 100-pixel width.
        self.triangle()["segmentation"] = [[50, 20, 120, 20, 50, 50], [10, 10, 20, 10, 10]]
        self.assertOnly(self.audit(), "polygon-points", "polygon-bounds")

    def test_part_that_cannot_be_read_leaves_the_box_and_area_unchecked(self):
        # They describe the whole polygon, and part 1 cannot be read. Checked against
        # part 0 alone, the box would be reported.
        self.triangle().update(
            segmentation=[[50, 20, 90, 20, 50, 50], [0, 0, 10, 0, 0, 10, 5]], bbox=[0, 0, 90, 50], area=650
        )
        self.assertOnly(self.audit(), "polygon-points")

    def test_box_that_does_not_fit_the_polygon(self):
        self.triangle()["bbox"] = [50, 20, 45, 30]
        self.assertOnly(self.audit(), "bbox-mismatch")

    def test_box_edge_tolerance_at_each_edge(self):
        # Each edge of the stored box may be 1 pixel from the same edge of the polygon's
        # extent, [50, 20, 40, 30], outward or inward.
        for inside, outside in (
            ([49, 20, 41, 30], [48.99, 20, 41.01, 30]),  # left
            ([51, 20, 39, 30], [51.01, 20, 38.99, 30]),
            ([50, 19, 40, 31], [50, 18.99, 40, 31.01]),  # top
            ([50, 21, 40, 29], [50, 21.01, 40, 28.99]),
            ([50, 20, 41, 30], [50, 20, 41.01, 30]),  # right
            ([50, 20, 39, 30], [50, 20, 38.99, 30]),
            ([50, 20, 40, 31], [50, 20, 40, 31.01]),  # bottom
            ([50, 20, 40, 29], [50, 20, 40, 28.99]),
        ):
            self.triangle()["bbox"] = inside
            self.assertOnly(self.audit())
            self.triangle()["bbox"] = outside
            self.assertOnly(self.audit(), "bbox-mismatch")

    def test_box_is_compared_edge_by_edge(self):
        # 1 pixel to the right and 1 pixel wider: x and width are each 1 off, but the right edge is 2 off.
        self.triangle()["bbox"] = [51, 20, 41, 30]
        self.assertOnly(self.audit(), "bbox-mismatch")

    def test_area_allowance_edge(self):
        # The triangle's outline is 40 + 30 + 50 = 120: allowance 0.5 * 120 + 1 = 61, above and below.
        for inside, outside in ((600 + 61, 600 + 62), (600 - 61, 600 - 62)):
            self.triangle()["area"] = inside
            self.assertOnly(self.audit())
            self.triangle()["area"] = outside
            findings = self.audit()
            self.assertOnly(findings, "area-mismatch")
            self.assertNotIn("width x height", findings[0].message)  # it is not the box's area

    def test_zero_area_on_a_thin_polygon(self):
        # A 100x2 triangle has area 100 and an allowance of about 102: the allowance alone would pass 0.
        self.triangle().update(segmentation=[[0, 0, 100, 0, 0, 2]], bbox=[0, 0, 100, 2], area=100)
        self.assertOnly(self.audit())
        self.triangle()["area"] = 0
        self.assertOnly(self.audit(), "area-mismatch")

    def test_known_limit_box_area_on_a_thin_polygon_passes(self):
        # The README's Tolerances section states this limit; this test keeps the two in step.
        self.triangle().update(segmentation=[[0, 0, 100, 0, 0, 2]], bbox=[0, 0, 100, 2], area=200)
        self.assertOnly(self.audit())

    def test_box_area_stored_as_polygon_area_is_named(self):
        self.triangle()["area"] = 40 * 30
        findings = self.audit()
        self.assertOnly(findings, "area-mismatch")
        self.assertTrue(findings[0].message.endswith("the stored value is the box's width x height"))


class Masks(Base):
    def test_size_given_as_width_height(self):
        # Read at that size, the mask's pixels would lie elsewhere, so its box is not checked.
        self.mask()["segmentation"]["size"] = [100, 80]
        self.assertOnly(self.audit(), "mask-rle")

    def test_size_that_is_not_two_positive_integers(self):
        for size in ([80], [True, 100], [0, 100], [80, -100], [80.0, 100]):
            self.setUp()
            self.mask()["segmentation"]["size"] = size
            findings = self.audit()
            self.assertOnly(findings, "mask-rle")
            self.assertEqual(findings[0].message, f"RLE size {size!r} is not [height, width]")

    def test_mask_of_another_size_is_still_read_at_its_own_size(self):
        # One column wider than its image: its area, and then its runs, are still checked.
        segmentation = self.mask()["segmentation"]
        segmentation.update(size=[80, 101], counts=segmentation["counts"][:-1] + [7757])
        self.mask()["area"] = 600
        self.assertOnly(self.audit(), "mask-rle", "area-mismatch")
        segmentation["counts"][-1] -= 1
        self.assertOnly(self.audit(), "mask-rle", "mask-rle")

    def test_runs_that_do_not_add_up(self):
        self.mask()["segmentation"]["counts"][-1] -= 1
        self.assertOnly(self.audit(), "mask-rle")

    def test_counts_that_cannot_be_decoded(self):
        self.mask()["segmentation"]["counts"] = "0!"
        self.assertOnly(self.audit(), "mask-rle")

    def test_counts_value_longer_than_any_run_can_be(self):
        self.mask()["segmentation"]["counts"] = "Q" * 12 + "0"
        findings = self.audit()
        self.assertOnly(findings, "mask-rle")
        self.assertIn("longer than 11 characters", findings[0].message)

    def test_empty_mask(self):
        self.mask()["segmentation"]["counts"] = [8000]
        self.assertOnly(self.audit(), "mask-rle")

    def test_compressed_counts_are_read(self):
        segmentation = self.mask()["segmentation"]
        segmentation["counts"] = encode_counts(segmentation["counts"])
        self.assertOnly(self.audit())

    def test_box_that_does_not_fit_the_mask(self):
        self.mask()["bbox"] = [2, 1, 5, 2]
        self.assertOnly(self.audit(), "bbox-mismatch")

    def test_area_within_one_pixel_of_the_pixel_count(self):
        # 6 pixels: 7 and 5 pass, 7.01 and 4.99 do not.
        for inside, outside in ((7, 7.01), (5, 4.99)):
            self.mask()["area"] = inside
            self.assertOnly(self.audit())
            self.mask()["area"] = outside
            self.assertOnly(self.audit(), "area-mismatch")

    def test_zero_area_on_a_one_pixel_mask(self):
        # 0 is within 1 pixel of 1: the tolerance alone would pass it.
        self.mask().update(bbox=[2, 1, 1, 1], area=1)
        self.mask()["segmentation"]["counts"] = [161, 1, 7838]
        self.assertOnly(self.audit())
        self.mask()["area"] = 0
        self.assertOnly(self.audit(), "area-mismatch")

    def test_mask_on_an_image_with_an_unusable_size_is_still_decoded(self):
        self.coco["images"][1]["width"] = "100"
        self.mask()["segmentation"]["counts"] = "0!"
        self.assertOnly(self.audit(), "bad-value", "mask-rle")

    def test_mask_too_large_to_check(self):
        # Its runs add up, but a pixel count this large cannot be compared with a stored area.
        self.coco["images"][1]["width"] = "100"
        self.mask()["segmentation"].update(size=[10 ** 200, 10 ** 200], counts=[0, 10 ** 400])
        findings = self.audit()
        self.assertOnly(findings, "bad-value", "mask-rle")
        self.assertIn("too large to check", findings[1].message)

    def test_mask_at_the_size_limit_is_checked(self):
        # 2**26 rows of 2**27 pixels: 2**53 pixels, the most that can be counted exactly.
        self.coco["images"][1].update(width=2 ** 27, height=2 ** 26)
        self.mask().update(bbox=[0, 0, 2 ** 27, 2 ** 26], area=2 ** 53)
        self.mask()["segmentation"].update(size=[2 ** 26, 2 ** 27], counts=[0, 2 ** 53])
        self.assertOnly(self.audit())
        self.coco["images"][1]["width"] += 1
        self.mask()["segmentation"]["size"][1] += 1
        findings = self.audit()
        self.assertOnly(findings, "mask-rle")
        self.assertIn("too large to check", findings[0].message)


class WholeExport(Base):
    def second_split(self):
        other = copy.deepcopy(self.coco)
        for image in other["images"]:
            image["file_name"] = "other-" + image["file_name"]
        return other

    def test_unused_category(self):
        self.coco["categories"].append({"id": 4, "name": "unused", "supercategory": ""})
        findings = self.audit()
        self.assertOnly(findings, "unused-category")
        self.assertEqual(findings[0].record, "category 4 'unused'")

    def test_unused_category_with_the_name_of_a_used_one(self):
        self.coco["categories"].append({"id": 4, "name": "fish_bbox", "supercategory": ""})
        findings = self.audit()
        self.assertOnly(findings, "unused-category")
        self.assertEqual(findings[0].record, "category 4 'fish_bbox'")

    def test_unused_category_without_a_usable_name(self):
        self.coco["categories"].append({"id": 4, "name": 5, "supercategory": ""})
        self.coco["categories"].append({"id": 5, "supercategory": ""})
        findings = self.audit()
        self.assertOnly(findings, "bad-value", "missing-key", "unused-category", "unused-category")
        unused = sorted(f.record for f in findings if f.code == "unused-category")
        self.assertEqual(unused, ["category 4 '5'", "category 5"])

    def test_renamed_file(self):
        self.coco["images"][0]["file_name"] = "a_jpg.rf.0123456789abcdef0123456789abcdef.jpg"
        findings = self.audit()
        self.assertOnly(findings, "renamed-file")
        self.assertIn("probably 'a.jpg'", findings[0].message)
        self.coco["images"][0]["extra"] = {"name": "a.jpg"}
        self.assertIn("keeps the original name, 'a.jpg'", self.audit()[0].message)

    def test_split_export(self):
        self.assertOnly(self.audit(self.coco, self.second_split()), "split-export")

    def test_category_used_in_one_split_only_is_not_unused(self):
        other = self.second_split()
        other["annotations"] = [a for a in other["annotations"] if a["category_id"] != 3]
        self.assertOnly(self.audit(self.coco, other), "split-export")

    def test_category_whose_id_repeats_in_one_split_is_used_there(self):
        # The first split declares category 1 twice and uses it; the second declares it once and does not.
        other = self.second_split()
        other["annotations"] = [a for a in other["annotations"] if a["category_id"] != 1]
        self.coco["categories"].append({"id": 1, "name": "fish_bbox", "supercategory": ""})
        self.assertOnly(self.audit(self.coco, other), "duplicate-id", "split-export")

    def test_same_images_in_two_splits(self):
        findings = self.audit(self.coco, copy.deepcopy(self.coco))
        self.assertOnly(findings, "split-export", "duplicate-file-name", "duplicate-file-name")


class CrossCheck(Base):
    def cross_and_summary(self):
        _, indexes = audit([Part("coco.json", self.coco)])
        findings, summary = crosscheck(indexes, [Part("datumaro.json", self.datumaro)])
        return [(f.code, f.record, f.message) for f in findings], summary

    def cross(self):
        return self.cross_and_summary()[0]

    def not_compared(self, reason, more=""):
        """The summary when only image a is left out, for this reason."""
        return f"2 images in both, 1 not compared (a: {reason}); 1 COCO and 1 Datumaro annotations compared{more}"

    def test_summary(self):
        self.assertEqual(self.cross_and_summary()[1], "2 images in both; 3 COCO and 3 Datumaro annotations compared")

    def test_record_missing_from_datumaro(self):
        self.datumaro["items"][0]["annotations"].pop()  # the polygon on a.jpg
        self.assertEqual(self.cross(), [("crosscheck-count", "a", "fish_polygon polygon: 0 in Datumaro, 1 in COCO")])

    def test_image_in_one_export_only(self):
        self.datumaro["items"][1]["image"]["path"] = "x.jpg"
        self.assertEqual(
            self.cross(),
            [
                ("crosscheck-image", "b", "in the COCO export only"),
                ("crosscheck-image", "x", "in the Datumaro export only"),
            ],
        )

    def test_different_label(self):
        self.datumaro["items"][0]["annotations"][0]["label_id"] = 1  # the box, now labelled fish_polygon
        self.assertEqual(
            self.cross(),
            [
                ("crosscheck-count", "a", "fish_bbox box: 0 in Datumaro, 1 in COCO"),
                ("crosscheck-count", "a", "fish_polygon box: 1 in Datumaro, 0 in COCO"),
            ],
        )

    def test_datumaro_label_out_of_range(self):
        for label_id in (-1, 3):
            self.setUp()
            self.datumaro["items"][0]["annotations"][0]["label_id"] = label_id  # the box
            self.assertEqual(
                self.cross(),
                [
                    ("crosscheck-count", "a", "(no label) box: 1 in Datumaro, 0 in COCO"),
                    ("crosscheck-count", "a", "fish_bbox box: 0 in Datumaro, 1 in COCO"),
                ],
            )

    def test_skeleton_and_points_match_coco_keypoints(self):
        for kind in ("skeleton", "points"):
            self.setUp()
            self.coco["categories"].append({"id": 4, "name": "fish_keypoint", "supercategory": ""})
            self.coco["annotations"].append(
                {"id": 4, "image_id": 1, "category_id": 4, "bbox": [10, 10, 20, 10], "area": 200,
                 "segmentation": [], "iscrowd": 0, "keypoints": [10, 10, 2, 30, 20, 2], "num_keypoints": 2}
            )
            self.datumaro["categories"]["label"]["labels"].append(
                {"name": "fish_keypoint", "parent": "", "attributes": []}
            )
            self.datumaro["items"][0]["annotations"].append(
                {"id": 0, "type": kind, "attributes": {}, "group": 0, "label_id": 3, "z_order": 0,
                 "points": [10, 10, 2, 30, 20, 2]}
            )
            self.assertOnly(self.audit())
            self.assertEqual(self.cross(), [])

    def test_records_with_other_defects_are_still_compared(self):
        # An image without a height and an annotation without an area are still in the export.
        del self.coco["images"][0]["height"]
        del self.box()["area"]
        self.assertEqual(self.cross_and_summary(), ([], "2 images in both; 3 COCO and 3 Datumaro annotations compared"))

    def test_references_with_a_decimal_point_are_compared(self):
        self.coco["images"][0]["id"] = 1.0
        self.box().update(image_id=1.0, category_id=1.0)
        self.assertEqual(self.cross_and_summary(), ([], "2 images in both; 3 COCO and 3 Datumaro annotations compared"))

    def test_each_reason_the_label_of_an_annotation_cannot_be_told(self):
        for change, reason in (
            (lambda: self.box().update(category_id=None), "an annotation has no usable category_id"),
            (lambda: self.box().update(category_id=99), "an annotation's category is not declared"),
            (
                lambda: self.coco["categories"].append({"id": 1, "name": "fish_bbox", "supercategory": ""}),
                "two or more categories use an annotation's category id",
            ),
            (lambda: self.coco["categories"][0].pop("name"), "an annotation's category has no usable name"),
        ):
            self.setUp()
            change()
            self.assertEqual(self.cross_and_summary(), ([], self.not_compared(reason)))

    def test_image_with_an_unreadable_segmentation_is_not_compared(self):
        self.triangle()["segmentation"] = "not a polygon"
        self.assertEqual(
            self.cross_and_summary(), ([], self.not_compared("an annotation's segmentation cannot be read"))
        )

    def test_images_that_share_an_id_are_not_compared(self):
        self.coco["images"].append({"id": 1, "file_name": "c.jpg", "width": 300, "height": 300})
        self.assertEqual(
            self.cross_and_summary(),
            (
                [("crosscheck-image", "c", "in the COCO export only")],
                self.not_compared("another image record has the same id"),
            ),
        )

    def test_image_without_a_usable_id_is_not_compared(self):
        self.coco["images"][0]["id"] = 1.5
        self.assertEqual(
            self.cross_and_summary(),
            (
                [],
                self.not_compared("its image record has no usable id", "; 2 COCO annotations not placed on any image"),
            ),
        )

    def test_images_with_the_same_name_without_folder_or_extension_are_not_compared(self):
        # Which of the two the Datumaro item is cannot be told.
        for first, second in (("a.jpg", "a.png"), ("train/a.jpg", "valid/a.jpg")):
            self.setUp()
            self.coco["images"][0]["file_name"] = first
            self.coco["images"].append({"id": 3, "file_name": second, "width": 100, "height": 80})
            self.coco["annotations"].append(dict(copy.deepcopy(self.box()), id=4, image_id=3))
            self.assertEqual(
                self.cross_and_summary(),
                ([], self.not_compared("2 COCO images have this name without folder or extension")),
            )

    def test_images_with_the_same_name_in_two_splits_are_not_compared(self):
        other = copy.deepcopy(self.coco)
        other["images"] = [other["images"][0]]
        other["annotations"] = [other["annotations"][0]]
        _, indexes = audit([Part("train.json", self.coco), Part("valid.json", other)])
        findings, summary = crosscheck(indexes, [Part("datumaro.json", self.datumaro)])
        self.assertEqual(
            (findings, summary), ([], self.not_compared("2 COCO images have this name without folder or extension"))
        )

    def test_renamed_file_matches_its_original_name(self):
        image = self.coco["images"][0]
        image["file_name"] = "a_jpg.rf.0123456789abcdef0123456789abcdef.jpg"
        self.assertEqual(self.cross(), [])
        image["extra"] = {"name": "a.jpg"}
        self.assertEqual(self.cross(), [])

    def test_image_without_a_usable_file_name(self):
        self.coco["images"][0]["file_name"] = 5
        cross, summary = self.cross_and_summary()
        self.assertEqual(
            cross,
            [
                (
                    "crosscheck-image",
                    "a",
                    "in the Datumaro export only, unless it is the COCO image record that has no usable file_name",
                )
            ],
        )
        self.assertTrue(summary.endswith("; 2 COCO annotations not placed on any image"), summary)

    def test_annotation_on_an_undeclared_image_is_counted_as_not_placed(self):
        self.box()["image_id"] = 99
        cross, summary = self.cross_and_summary()
        self.assertEqual(
            cross,
            [
                (
                    "crosscheck-count",
                    "a",
                    "fish_bbox box: 1 in Datumaro, 0 in COCO; "
                    "1 COCO annotation could not be placed on an image and may account for this",
                )
            ],
        )
        self.assertEqual(
            summary,
            "2 images in both; 2 COCO and 3 Datumaro annotations compared; 1 COCO annotation not placed on any image",
        )

    def test_not_placed_note_only_where_coco_has_fewer(self):
        self.box()["image_id"] = 99
        self.datumaro["items"][1]["annotations"].pop()  # the mask on b.jpg
        self.assertEqual(
            self.cross(),
            [
                (
                    "crosscheck-count",
                    "a",
                    "fish_bbox box: 1 in Datumaro, 0 in COCO; "
                    "1 COCO annotation could not be placed on an image and may account for this",
                ),
                ("crosscheck-count", "b", "fish_mask mask: 0 in Datumaro, 1 in COCO"),
            ],
        )


class Documentation(unittest.TestCase):
    def test_readme_lists_every_finding_code_with_its_severity(self):
        with open(os.path.join(HERE, os.pardir, "README.md"), encoding="utf-8") as handle:
            readme = handle.read()
        rows = dict(re.findall(r"^\| `([a-z-]+)` \| (defect|warning) \|", readme, flags=re.M))
        self.assertEqual(rows, {code: severity for code, (severity, _) in CODES.items()})


if __name__ == "__main__":
    unittest.main()
