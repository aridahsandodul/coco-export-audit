# coco-export-audit

**Reads a COCO annotation export and reports what is wrong with it: references that point nowhere, shapes that leave their image, boxes and areas that do not match their shapes, and records that a second export of the same task kept but this one lost.**

Annotation quality is usually judged in the tool. This reads the file the tool exported, which is what a downstream team receives. Standard library only; nothing to install.

---

## What it found in two real exports

Both exports belong to my [fish annotation portfolio](https://github.com/aridahsandodul/fish-annotation-portfolio), where their defects were found by hand first. **This tool reproduces each of those defects that lives in the JSON, and reports nothing else.** The tests hold it to both halves of that.

These were run from this folder, with the portfolio cloned next to it.

### CVAT: the COCO export, cross-checked against the Datumaro export of the same task

```text
$ python -m coco_audit "../fish-annotation-portfolio/CVAT exports/cvat_fish_run_2026-08-06_FINAL_COCO.zip" --datumaro "../fish-annotation-portfolio/CVAT exports/cvat_fish_run_2026-08-06_FINAL_DATUMARO.zip"
coco-export-audit 0.1.0
Read 1 COCO file:
  [1] cvat_fish_run_2026-08-06_FINAL_COCO.zip:annotations/instances_default.json
      10 images, 10 categories, 28 annotations (box 11, polygon 14, mask 3)
Read 1 Datumaro file:
  cvat_fish_run_2026-08-06_FINAL_DATUMARO.zip:annotations/default.json
      10 items, 30 annotations (bbox 11, mask 3, polygon 14, skeleton 2)
Cross-check: 10 images in both; 28 COCO and 30 Datumaro annotations compared

DEFECT   crosscheck-count     07_keypoint: fish_keypoint keypoints: 1 in Datumaro, 0 in COCO
DEFECT   crosscheck-count     08_keypoint: fish_keypoint keypoints: 1 in Datumaro, 0 in COCO
WARNING  unused-category      [1] category 5 'fish_keypoint': declared, but no annotation uses it
WARNING  unused-category      [1] category 6 'snout': declared, but no annotation uses it
WARNING  unused-category      [1] category 7 'eye': declared, but no annotation uses it
WARNING  unused-category      [1] category 8 'dorsal_origin': declared, but no annotation uses it
WARNING  unused-category      [1] category 9 'pelvic_origin': declared, but no annotation uses it
WARNING  unused-category      [1] category 10 'tail_fork': declared, but no annotation uses it

8 findings: 2 defects, 6 warnings.
$ echo $?
1
```

The Datumaro export has 30 annotations and the COCO export has 28. **The two missing records are the fish skeletons on `07_keypoint` and `08_keypoint`.** The COCO file still declares `fish_keypoint` and its five point categories, and nothing uses them.

### Roboflow: the COCO Segmentation export, version 1

```text
$ python -m coco_audit "../fish-annotation-portfolio/Roboflow export/aquaculture-fish-segmentation.v1i.coco-segmentation.zip"
coco-export-audit 0.1.0
Read 2 COCO files:
  [1] aquaculture-fish-segmentation.v1i.coco-segmentation.zip:train/_annotations.coco.json
      4 images, 4 categories, 12 annotations (polygon 8, mask 4)
  [2] aquaculture-fish-segmentation.v1i.coco-segmentation.zip:valid/_annotations.coco.json
      1 image, 4 categories, 2 annotations (polygon 2)

DEFECT   area-mismatch        [1] annotation 1: stored area 527310, mask pixel count 34349 (15.35x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 2: stored area 82800, mask pixel count 43948 (1.88x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 3: stored area 290166, mask pixel count 173230 (1.68x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 4: stored area 342280, mask pixel count 34841 (9.82x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 5: stored area 213070.15, polygon area 120626.53 (1.77x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 6: stored area 137515.15, polygon area 71028.05 (1.94x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 7: stored area 124914.49, polygon area 79578.57 (1.57x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 8: stored area 530878.67, polygon area 38324.10 (13.85x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 9: stored area 68421.73, polygon area 32801.43 (2.09x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 10: stored area 24878.06, polygon area 12369.65 (2.01x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 11: stored area 10891.65, polygon area 4669.77 (2.33x); the stored value is the box's width x height
DEFECT   area-mismatch        [1] annotation 12: stored area 3743.00, polygon area 2247.51 (1.67x); the stored value is the box's width x height
DEFECT   area-mismatch        [2] annotation 1: stored area 88807.96, polygon area 57061.74 (1.56x); the stored value is the box's width x height
DEFECT   area-mismatch        [2] annotation 2: stored area 524969.61, polygon area 38220.33 (13.74x); the stored value is the box's width x height
WARNING  renamed-file         [1] image 0: '10_segmentation_jpg.rf.82e2811402497a74da842ce4ba96bb96.jpg' follows an exporter's renaming pattern; its 'extra' field keeps the original name, '10_segmentation.jpg'
WARNING  renamed-file         [1] image 1: '09_segmentation_jpg.rf.8c32232eb3b231751a1dd81dd42ac938.jpg' follows an exporter's renaming pattern; its 'extra' field keeps the original name, '09_segmentation.jpg'
WARNING  renamed-file         [1] image 2: '05_polygon_jpg.rf.fd096690a54d8dd9fd1ce4fb83b0e8c7.jpg' follows an exporter's renaming pattern; its 'extra' field keeps the original name, '05_polygon.jpg'
WARNING  renamed-file         [1] image 3: '04_polygon_jpg.rf.46b89eefe5f4c11ac4510bd4ebc27291.jpg' follows an exporter's renaming pattern; its 'extra' field keeps the original name, '04_polygon.jpg'
WARNING  renamed-file         [2] image 0: '06_polygon_jpg.rf.0dbb35ec27eb63049d624a15f904b74d.jpg' follows an exporter's renaming pattern; its 'extra' field keeps the original name, '06_polygon.jpg'
WARNING  unused-category      category 0 'aquaculture-fish-segmentation': declared in 2 of 2 files; no annotation in any of them uses it
WARNING  split-export         2 files: [1] has 4 images and 12 annotations; [2] has 1 image and 2 annotations

21 findings: 14 defects, 7 warnings.
$ echo $?
1
```

**All 14 stored areas are the width times the height of the annotation's box**, from 1.56 to 15.35 times the area of the polygon or mask. Each image record keeps its original file name in its `extra` field.

| Defect documented in the portfolio | What this tool reports |
|---|---|
| CVAT's COCO export dropped two skeleton records | `crosscheck-count` on `07_keypoint` and `08_keypoint` |
| ... and still declares the keypoint categories | `unused-category`, six times |
| Roboflow still declares the deleted class `aquaculture-fish-segmentation` | `unused-category` |
| Roboflow split the 14 annotations across train and valid, 12 and 2 | `split-export` |
| Roboflow stored bounding-box area as segmentation area | `area-mismatch`, 14 times |
| Roboflow rewrote every file name | `renamed-file`, 5 times |
| Roboflow's two README files: one names the deleted class, one states a licence without naming the upstream source | Not checked: they are text files, not the JSON |

---

## What it checks

| Code | Severity | Reports |
|---|---|---|
| `missing-key` | defect | A record, or the file, lacks a key this tool needs. Images: `id`, `file_name`, `width`, `height`. Annotations: `id`, `image_id`, `category_id`, `bbox`, `area`. Categories: `id`, `name`. |
| `bad-value` | defect | An id, image size, file name, box, area or segmentation of the wrong type |
| `duplicate-id` | defect | Two images, annotations or categories in one file share an id |
| `duplicate-file-name` | defect | Two image records share a file name, in one file or across split files |
| `bad-reference` | defect | An annotation points to an image or category that is not declared |
| `box-size` | defect | A box with no polygon or mask has zero or negative width or height |
| `box-bounds` | defect | A box with no polygon or mask reaches outside its image |
| `polygon-points` | defect | A polygon is not a list of coordinate lists, or a part has fewer than 3 points, an odd number of coordinates, or zero area |
| `polygon-bounds` | defect | A polygon point lies outside its image |
| `mask-rle` | defect | A mask's size differs from its image's, its runs do not add up to its size, its counts cannot be decoded, or it has no pixels |
| `bbox-mismatch` | defect | The stored box is more than 1 pixel off the extent of its polygon or mask |
| `area-mismatch` | defect | The stored area does not match the box, polygon or mask (see Tolerances), and says so when the stored value is the box's area |
| `unused-category` | warning | A category is declared but no annotation names it; in a split export, in none of the files |
| `renamed-file` | warning | A file name follows a known exporter renaming pattern. There is one so far, Roboflow's, seen in one export |
| `split-export` | warning | The export is spread over several files, with each file's counts |
| `crosscheck-image` | defect | With `--datumaro`: an image is in one export but not the other |
| `crosscheck-count` | defect | With `--datumaro`: an image has a different number of annotations of one label and type in the two exports |

The cross-check matches images by file name, without folder or extension. Datumaro `bbox`, `polygon` and `mask` annotations match COCO boxes, polygons and masks; Datumaro `points` and `skeleton` match COCO annotations with keypoints. **When the counts differ, one export lost or added records, and the check cannot tell you which.**

---

## Tolerances

Each threshold is written down with the measurement behind it. A threshold nobody can explain is how a check starts hiding defects.

- **Polygon area:** the stored area may differ from the exact (shoelace) area by a band half a pixel wide along the outline, plus one pixel: `0.5 x outline length + 1`. That is the scale of the change when a shape is drawn onto whole pixels. **The 14 CVAT polygons use at most 5.6% of this allowance. The 10 Roboflow polygons miss by 12 to 425 times the allowance.**
- **Box area,** for a box with no polygon or mask: width x height, with the same allowance along the box's outline.
- **Mask area:** the decoded pixel count, within 1 pixel. The 3 CVAT masks match exactly.
- **Box against shape:** 1 pixel. All 31 polygon and mask boxes in the two exports match their shapes within 0.005 pixels.
- **Image bounds:** 0.001 pixels, for floating-point rounding.

---

## Use

```text
python -m coco_audit EXPORT [EXPORT ...] [--datumaro PATH] [--ignore CODES]
```

- `EXPORT`: a COCO JSON file or a zip. Give several for an export split into train, valid and test files. **Everything given is read as one export.** In a zip, every `.json` file that is a COCO document is read.
- `--datumaro PATH`: a Datumaro JSON file or zip of the same task, to cross-check the counts.
- `--ignore CODES`: codes to leave out, separated by commas. For example, `--ignore split-export` for an export split on purpose.

**Exit status is 0 when nothing is found, 1 when something is, and 2 when an input cannot be read**, so it drops into a pre-delivery script.

Requires Python 3.9 or newer. Run it from this folder; there is nothing to install.

---

## Tests

```text
python -m unittest -v
```

- **Both ways, on hand-made data** (`tests/test_checks.py`): a clean two-image export must produce no findings. Each test changes one thing and expects exactly the finding that change should cause. Tolerances are tested at their edges.
- **Known answers, on real data** (`tests/test_known_answers.py`): the defects in the table above, plus a count of everything reported, so a new false finding fails too.
- **The mask decoder against real data** (`tests/test_geometry.py`): CVAT's Datumaro export stores its 3 masks as compressed strings and its COCO export stores them as plain runs. Both must decode to the same runs.

Where each fixture came from, byte for byte, is in [tests/fixtures/README.md](tests/fixtures/README.md).

---

## The part worth reading

**[docs/CHECKS_THAT_WERE_WRONG.md](docs/CHECKS_THAT_WERE_WRONG.md)** lists the checks that were wrong while this was built, and how each was caught.

---

## What this is not

- **Not an accuracy measure.** It checks whether an export is internally consistent and complete. **Whether the right label was applied is a question about the data, and nothing here can answer it.**
- **Not a verdict on which export is right.** The cross-check reports where two exports disagree.
- **Not finished.** Not checked yet: `iscrowd`; near-duplicate masks (frame `09_segmentation` in the portfolio holds a manual and an assisted mask of the same fish on purpose); keypoint records themselves, against their category's keypoint names; attributes; mask pixels across the two exports; text files in a package; category lists that differ between split files; formats other than COCO and Datumaro.

[annotation-export-qa](https://github.com/aridahsandodul/annotation-export-qa) covers Label Studio exports, audio coverage and CVAT video tracks.

MIT licensed.
