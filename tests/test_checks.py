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
        # Which image annotation 1 is on is unknown, so it is not checked against either image's bounds.
        self.coco["images"].append({"id": 1, "file_name": "c.jpg", "width": 300, "height": 300})
        self.box()["bbox"] = [150, 150, 30, 20]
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
    def test_zero_width(self):
        self.box()["bbox"][2] = 0
        self.assertOnly(self.audit(), "box-size")

    def test_each_edge_of_the_image(self):
        # The box is 30x20 at (10, 10) on a 100x80 image: left, top, right, bottom.
        for position, value in ((0, -1), (1, -1), (0, 71), (1, 61)):
            self.setUp()
            self.box()["bbox"][position] = value
            self.assertOnly(self.audit(), "box-bounds")

    def test_bounds_tolerance_edge(self):
        # Bounds allow 0.001 pixels for floating-point rounding.
        self.box()["bbox"][0] = -0.0009
        self.assertOnly(self.audit())
        self.box()["bbox"][0] = -0.0011
        self.assertOnly(self.audit(), "box-bounds")

    def test_box_value_that_is_not_finite_or_is_a_boolean(self):
        for value in (float("nan"), float("inf"), True):
            self.setUp()
            self.box()["bbox"][2] = value
            self.assertOnly(self.audit(), "bad-value")

    def test_area_allowance_edge(self):
        # A 30x20 box has a 100-pixel outline: allowance 0.5 * 100 + 1 = 51.
        self.box()["area"] = 600 + 51
        self.assertOnly(self.audit())
        self.box()["area"] = 600 + 52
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

    def test_area_that_is_not_a_number(self):
        self.box()["area"] = "600"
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
    def test_flat_list_instead_of_a_list_of_polygons_is_one_finding(self):
        self.triangle()["segmentation"] = [50, 20, 90, 20, 50, 50]
        self.assertOnly(self.audit(), "polygon-points")

    def test_too_few_points(self):
        self.triangle()["segmentation"] = [[50, 20, 90, 20]]
        self.assertOnly(self.audit(), "polygon-points")

    def test_odd_number_of_coordinates(self):
        self.triangle()["segmentation"] = [[50, 20, 90, 20, 50]]
        self.assertOnly(self.audit(), "polygon-points")

    def test_coordinate_that_is_not_a_number(self):
        self.triangle()["segmentation"] = [[50, 20, "90", 20, 50, 50]]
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

    def test_box_that_does_not_fit_the_polygon(self):
        self.triangle()["bbox"] = [50, 20, 45, 30]
        self.assertOnly(self.audit(), "bbox-mismatch")

    def test_box_edge_tolerance(self):
        # Each edge of the stored box may be 1 pixel from the polygon's extent, whose right edge is at x = 90.
        self.triangle()["bbox"] = [50, 20, 41, 30]
        self.assertOnly(self.audit())
        self.triangle()["bbox"] = [50, 20, 41.01, 30]
        self.assertOnly(self.audit(), "bbox-mismatch")

    def test_box_is_compared_edge_by_edge(self):
        # 1 pixel to the right and 1 pixel wider: x and width are each 1 off, but the right edge is 2 off.
        self.triangle()["bbox"] = [51, 20, 41, 30]
        self.assertOnly(self.audit(), "bbox-mismatch")

    def test_area_allowance_edge(self):
        # The triangle's outline is 40 + 30 + 50 = 120: allowance 0.5 * 120 + 1 = 61.
        self.triangle()["area"] = 600 + 61
        self.assertOnly(self.audit())
        self.triangle()["area"] = 600 + 62
        self.assertOnly(self.audit(), "area-mismatch")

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
        self.mask()["segmentation"]["size"] = [100, 80]
        self.assertOnly(self.audit(), "mask-rle")

    def test_size_that_is_not_height_and_width(self):
        self.mask()["segmentation"]["size"] = [80]
        self.assertOnly(self.audit(), "mask-rle")

    def test_runs_that_do_not_add_up(self):
        self.mask()["segmentation"]["counts"][-1] -= 1
        self.assertOnly(self.audit(), "mask-rle")

    def test_counts_that_cannot_be_decoded(self):
        self.mask()["segmentation"]["counts"] = "0!"
        self.assertOnly(self.audit(), "mask-rle")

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
        self.mask()["area"] = 7
        self.assertOnly(self.audit())
        self.mask()["area"] = 7.01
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

    def test_summary(self):
        self.assertEqual(self.cross_and_summary()[1], "2 images in both; 3 COCO and 3 Datumaro annotations compared")

    def test_record_missing_from_datumaro(self):
        self.datumaro["items"][0]["annotations"].pop()  # the polygon on a.jpg
        self.assertEqual(self.cross(), [("crosscheck-count", "a", "fish_polygon polygon: 0 in Datumaro, 1 in COCO")])

    def test_image_in_one_export_only(self):
        self.datumaro["items"][1]["image"]["path"] = "x.jpg"
        self.assertEqual(
            self.cross(),
            [("crosscheck-image", "b", "in the COCO export only"), ("crosscheck-image", "x", "in the Datumaro export only")],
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

    def test_skeleton_matches_coco_keypoints(self):
        self.coco["categories"].append({"id": 4, "name": "fish_keypoint", "supercategory": ""})
        self.coco["annotations"].append(
            {"id": 4, "image_id": 1, "category_id": 4, "bbox": [10, 10, 20, 10], "area": 200,
             "segmentation": [], "iscrowd": 0, "keypoints": [10, 10, 2, 30, 20, 2], "num_keypoints": 2}
        )
        self.datumaro["categories"]["label"]["labels"].append({"name": "fish_keypoint", "parent": "", "attributes": []})
        self.datumaro["items"][0]["annotations"].append(
            {"id": 0, "type": "skeleton", "attributes": {}, "group": 0, "label_id": 3, "z_order": 0,
             "points": [10, 10, 2, 30, 20, 2]}
        )
        self.assertOnly(self.audit())
        self.assertEqual(self.cross(), [])

    def test_records_with_other_defects_are_still_compared(self):
        # An image without a height and an annotation without an area are still in the export.
        del self.coco["images"][0]["height"]
        del self.box()["area"]
        self.assertEqual(self.cross_and_summary(), ([], "2 images in both; 3 COCO and 3 Datumaro annotations compared"))

    def test_image_with_an_annotation_whose_category_cannot_be_named_is_not_compared(self):
        del self.coco["categories"][0]["name"]
        self.assertEqual(
            self.cross_and_summary(),
            (
                [],
                "2 images in both, 1 not compared (a: an annotation's category cannot be named); "
                "1 COCO and 1 Datumaro annotations compared",
            ),
        )

    def test_images_that_share_an_id_are_not_compared(self):
        self.coco["images"].append({"id": 1, "file_name": "c.jpg", "width": 300, "height": 300})
        cross, summary = self.cross_and_summary()
        self.assertEqual(cross, [("crosscheck-image", "c", "in the COCO export only")])
        self.assertIn("1 not compared (a: another image record has the same id)", summary)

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


class Documentation(unittest.TestCase):
    def test_readme_lists_every_finding_code_with_its_severity(self):
        with open(os.path.join(HERE, os.pardir, "README.md"), encoding="utf-8") as handle:
            readme = handle.read()
        rows = dict(re.findall(r"^\| `([a-z-]+)` \| (defect|warning) \|", readme, flags=re.M))
        self.assertEqual(rows, {code: severity for code, (severity, _) in CODES.items()})


if __name__ == "__main__":
    unittest.main()
