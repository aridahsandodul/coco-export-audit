"""Every check, tested both ways on hand-made data.

The clean fixture has two 100x80 images. On a.jpg: a 30x20 box (annotation 1)
and a triangle with area 600 (annotation 2). On b.jpg: a 6-pixel mask
(annotation 3). The clean fixture must produce no findings; each test changes
one thing and expects exactly the findings that change should cause.
"""
import copy
import json
import os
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
        del self.coco["categories"]
        self.assertOnly(self.audit(), "missing-key", "bad-reference", "bad-reference", "bad-reference")

    def test_bbox_that_is_not_four_numbers(self):
        self.box()["bbox"] = [10, 10, 30]
        self.assertOnly(self.audit(), "bad-value")

    def test_unusable_image_size_skips_geometry_without_false_references(self):
        self.coco["images"][0]["width"] = "100"
        self.assertOnly(self.audit(), "bad-value")

    def test_duplicate_annotation_id(self):
        self.triangle()["id"] = 1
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


class Boxes(Base):
    def test_zero_width(self):
        self.box()["bbox"][2] = 0
        self.assertOnly(self.audit(), "box-size")

    def test_box_outside_the_image(self):
        self.box()["bbox"][0] = 80  # 80 + 30 > 100
        self.assertOnly(self.audit(), "box-bounds")

    def test_area_allowance_edge(self):
        # A 30x20 box has a 100-pixel outline: allowance 0.5 * 100 + 1 = 51.
        self.box()["area"] = 600 + 51
        self.assertOnly(self.audit())
        self.box()["area"] = 600 + 52
        self.assertOnly(self.audit(), "area-mismatch")

    def test_keypoint_annotation_area_is_not_checked(self):
        self.box()["keypoints"] = [15, 15, 2]
        self.box()["area"] = 0
        self.assertOnly(self.audit())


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

    def test_zero_area(self):
        self.triangle()["segmentation"] = [[50, 20, 70, 20, 90, 20]]
        self.assertOnly(self.audit(), "polygon-points")

    def test_point_outside_the_image(self):
        self.triangle().update(segmentation=[[50, 20, 110, 20, 50, 50]], bbox=[50, 20, 60, 30], area=900)
        self.assertOnly(self.audit(), "polygon-bounds")

    def test_box_that_does_not_fit_the_polygon(self):
        self.triangle()["bbox"] = [50, 20, 45, 30]
        self.assertOnly(self.audit(), "bbox-mismatch")

    def test_box_within_one_pixel_passes(self):
        self.triangle()["bbox"] = [50, 20, 41, 30]
        self.assertOnly(self.audit())

    def test_area_allowance_edge(self):
        # The triangle's outline is 40 + 30 + 50 = 120: allowance 0.5 * 120 + 1 = 61.
        self.triangle()["area"] = 600 + 61
        self.assertOnly(self.audit())
        self.triangle()["area"] = 600 + 62
        self.assertOnly(self.audit(), "area-mismatch")

    def test_box_area_stored_as_polygon_area_is_named(self):
        self.triangle()["area"] = 40 * 30
        findings = self.audit()
        self.assertOnly(findings, "area-mismatch")
        self.assertTrue(findings[0].message.endswith("the stored value is the box's width x height"))


class Masks(Base):
    def test_size_given_as_width_height(self):
        self.mask()["segmentation"]["size"] = [100, 80]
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

    def test_area_must_equal_the_pixel_count(self):
        self.mask()["area"] = 7
        self.assertOnly(self.audit())
        self.mask()["area"] = 8
        self.assertOnly(self.audit(), "area-mismatch")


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
    def cross(self):
        _, indexes = audit([Part("coco.json", self.coco)])
        findings, _ = crosscheck(indexes, [Part("datumaro.json", self.datumaro)])
        return [(f.code, f.record, f.message) for f in findings]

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


class Documentation(unittest.TestCase):
    def test_readme_lists_every_finding_code(self):
        with open(os.path.join(HERE, os.pardir, "README.md"), encoding="utf-8") as handle:
            readme = handle.read()
        self.assertEqual([code for code in CODES if f"`{code}`" not in readme], [])


if __name__ == "__main__":
    unittest.main()
