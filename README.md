# coco-export-audit

**This tool reads a COCO annotation export and reports what's wrong with it: references that point nowhere, shapes that leave their image, boxes and areas that don't match their shapes, and records that a second export of the same task kept but this one lost.**

Annotation quality is usually judged inside the annotation tool. This tool reads the exported file instead, since that's what a downstream team receives. It uses only Python's standard library, so there's nothing to install.

Built with an AI coding agent (Claude); I directed and edited the code.

---

## What it found in 2 real exports

Both exports come from my [fish annotation portfolio](https://github.com/aridahsandodul/fish-annotation-portfolio), where their defects were found by hand first. **This tool finds each of those defects that lives in the JSON, and reports nothing else.** The tests hold it to both halves of that.

Both runs below were made from this folder, with the portfolio cloned next to it.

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

The Datumaro export has 30 annotations and the COCO export has 28. **The 2 missing records are the fish skeletons on `07_keypoint` and `08_keypoint`.** The COCO file still declares `fish_keypoint` and its 5 point categories, and nothing uses them.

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
| CVAT's COCO export dropped 2 skeleton records | `crosscheck-count` on `07_keypoint` and `08_keypoint` |
| ... and still declares the keypoint categories | `unused-category`, 6 times |
| Roboflow still declares the deleted class `aquaculture-fish-segmentation` | `unused-category` |
| Roboflow split the 14 annotations across train and valid, 12 and 2 | `split-export` |
| Roboflow stored bounding-box area as segmentation area | `area-mismatch`, 14 times |
| Roboflow rewrote every file name | `renamed-file`, 5 times |
| Roboflow's 2 README files: one names the deleted class, and one states a license without naming the upstream source | Not checked yet: they're text files, and the tool reads only the JSON |

---

## What it checks

| Code | Severity | Reports |
|---|---|---|
| `missing-key` | defect | A record, or the file, lacks a key this tool needs. Images: `id`, `file_name`, `width`, `height`. Annotations: `id`, `image_id`, `category_id`, `bbox`, `area`. Categories: `id`, `name`. The record still gets every check that doesn't need the missing key. |
| `bad-value` | defect | A section that isn't a list, a record that isn't an object, or an id, image size, file name, category name, box, area or segmentation of the wrong type. Also an impossible value: an image width or height that isn't a positive whole number, a box value that isn't a finite number, or a negative area. An id written with a decimal point, such as `1.0`, is reported here and otherwise read as the whole number: image `1.0` is image `1`. |
| `duplicate-id` | defect | Two images, annotations or categories in one file share an id. Checks that need to know which record the id means, such as an annotation's image bounds, skip that id. |
| `duplicate-file-name` | defect | Two image records share a file name, in one file or across split files |
| `bad-reference` | defect | An annotation points to an image or category that no record declares. A record with a defect of its own, such as a missing key, still declares its id. |
| `box-size` | defect | A box with no polygon or mask has zero or negative width or height |
| `box-bounds` | defect | A box with no polygon or mask reaches outside its image |
| `polygon-points` | defect | A polygon isn't a list of coordinate lists, or a part has fewer than 3 points, an odd number of coordinates, or zero area |
| `polygon-bounds` | defect | A polygon point lies outside its image |
| `mask-rle` | defect | A mask's size differs from its image's, its runs don't add up to its size, its counts can't be decoded, it has no pixels, or it's too large to count exactly. A value in compressed counts longer than 11 characters isn't read, since no run of a mask small enough to count needs more. A mask whose size differs from its image's is still decoded at its own size: its runs and area are checked, but its box isn't, since where its pixels lie depends on which size is right. |
| `bbox-mismatch` | defect | An edge of the stored box is more than 1 pixel from the same edge of its polygon or mask |
| `area-mismatch` | defect | The stored area is zero or doesn't match the box, polygon or mask (see Tolerances), and the finding says so when the stored value is the box's area |
| `unused-category` | warning | A category is declared but no annotation names it; in a split export, in none of the files. A category is its id and its name together, so an unused id that shares a used category's name is reported too. |
| `renamed-file` | warning | A file name follows a known exporter renaming pattern. There's one so far: Roboflow's, seen in 1 export |
| `split-export` | warning | The export is spread over several files, with each file's counts |
| `crosscheck-image` | defect | With `--datumaro`: an image is in one export but not the other |
| `crosscheck-count` | defect | With `--datumaro`: an image has a different number of annotations of one label and type in the 2 exports |

The cross-check matches images by file name, without folder or extension, and a file renamed by an exporter also matches its original name. Datumaro `bbox`, `polygon` and `mask` annotations match COCO boxes, polygons and masks. Datumaro `points` and `skeleton` match COCO annotations with keypoints. **When the counts differ, one export lost or added records, and the check can't tell you which.**

The cross-check doesn't guess at a COCO record it can't read. It leaves an image out of the comparison, and the summary line names it with the reason, when:

- one of its annotations has no usable `category_id`, names a category no record declares, names a category id that 2 or more categories use, or names a category with no usable name;
- one of its annotations, other than one with keypoints, has a segmentation that isn't a list, an object or null;
- its image record has no usable id, or another image record has the same id;
- 2 or more COCO images have its name without folder or extension, such as `a.jpg` and `a.png`, or `train/a.jpg` and `valid/a.jpg`, since there's no telling which of them a Datumaro item is.

Annotations that can't be placed on any image are counted in the summary line, and any count finding they could explain says so.

---

## Tolerances

Each threshold below comes with the measurement behind it. A threshold nobody can explain is how a check starts hiding defects.

- **Polygon area:** the stored area may differ from the exact (shoelace) area by a band half a pixel wide along the outline, plus 1 pixel: `0.5 x outline length + 1`. That's the scale of the change when a shape is drawn onto whole pixels. **The 14 CVAT polygons use at most 5.6% of this allowance. The 10 Roboflow polygons miss by 12 to 425 times the allowance.**
- **Box area,** for a box with no polygon or mask: width x height, with the same allowance along the box's outline.
- **Mask area:** the decoded pixel count, within 1 pixel. The 3 CVAT masks match exactly.
- **Zero area** is an `area-mismatch` for any box, polygon or mask, whatever the allowance. A small shape needs this: a 2x2 box has an allowance of 5, more than its area of 4.
- **Box against shape:** 1 pixel at each edge. All 31 polygon and mask boxes in the 2 exports match their shapes within 0.006 pixels at every edge.
- **Image bounds:** 0.001 pixels, for floating-point rounding.
- **Keypoint annotations:** the stored area isn't compared with the box. A negative area is still a `bad-value`.

**A known limit: long, thin shapes.** The allowance grows with the outline, so for a long, thin shape it can be larger than the shape's own area. A 100x2 triangle has an area of 100 and an allowance of about 102, so a stored area of 200, the width x height of its box, passes. A test holds this limit as it is, so this note and the code change together.

---

## Use

```text
python -m coco_audit EXPORT [EXPORT ...] [--datumaro PATH] [--ignore CODES]
```

- `EXPORT`: a COCO JSON file or a zip. Give several for an export split into train, valid and test files. **Everything given is read as one export.** In a zip, every file whose name ends in `.json`, in any case, is read, except the files macOS adds: those in a `__MACOSX` folder or with a name that starts with `._`. Each COCO document among them, an object with `images` and `annotations`, is checked and listed, and any other JSON is skipped without a note. The run stops with exit status 2 when one of them can't be read as UTF-8 JSON, when 2 of them have the same name, or when none is a COCO document.
- `--datumaro PATH`: a Datumaro JSON file or zip of the same task, to cross-check the counts. A zip is read as above, with Datumaro documents, objects with an `items` list and a `categories` object, in place of COCO ones.
- `--ignore CODES`: codes to leave out, separated by commas. For example, `--ignore split-export` for an export split on purpose.

**Exit status is 0 when nothing is found, 1 when something is, 2 when an input can't be read, and 3 when the tool itself fails**, so it drops into a pre-delivery script. An error inside the tool exits 3, so it can't be mistaken for findings about the export. When the report goes to a program that stops reading it early, such as `head`, or that exits before reading any of it, the exit status is still the one for the whole report.

It needs Python 3.9 or newer. Run it from this folder; there's nothing to install.

---

## Tests

```text
python -m unittest -v
```

- **Both ways, on hand-made data** (`tests/test_checks.py`): a clean 2-image export must produce no findings. Each test changes one thing and expects exactly the findings that change should cause. Some change 2 things, to check that one defect doesn't hide another or invent a new one. Each tolerance is tested on both sides of its edge: image bounds at all 4 edges, for boxes and for polygons; the stored box at each edge of its polygon, outward and inward, a comparison masks share; each area allowance above and below the true area, for boxes, polygons and masks; and the largest mask that's counted.
- **Known answers, on real data** (`tests/test_known_answers.py`): the defects in the table above, plus a count of everything reported, so a new false finding fails too. The same exports packed in zips give the same answers. In a zip, the files macOS adds are left out, and a name ending in `.JSON` is read.
- **This README's examples** (`tests/test_known_answers.py`): both runs above, on zips rebuilt from the fixtures under the portfolio's zip and file names, must print what's shown here, byte for byte, and exit with the status shown.
- **The command line** (`tests/test_known_answers.py`): each exit status, including inputs that can't be read (JSON that's cut off or not UTF-8, nesting too deep to parse, an integer of 5,000 digits, a file given twice under 2 spellings, and zips with a damaged member, a member name that isn't UTF-8, damaged LZMA data where Python has LZMA, 2 files with the same name, or a simulated failure to read), a number too large to use, a report whose reader stops early or reads none of it, and a write that fails on a file, which stays an error.
- **Broken versions of the code** (`tools/mutants.py`): makes 86 copies of the code, each with a single deliberate bug, and runs the tests against each. Every copy must fail at least one test. A run that takes more than 2 minutes is stopped and counts as failing, and the script says so. Run it with `python tools/mutants.py`. It took 112 seconds on the machine it was written on, and it leaves nothing behind.
- **The mask decoder against real data** (`tests/test_geometry.py`): CVAT's Datumaro export stores its 3 masks as compressed strings, and its COCO export stores them as plain runs. Both must decode to the same runs. A compressed value longer than 11 characters isn't read, since no run of the largest mask that's counted needs more.

Where each fixture came from, byte for byte, is in [tests/fixtures/README.md](tests/fixtures/README.md).

---

## The part worth reading

**[docs/CHECKS_THAT_WERE_WRONG.md](docs/CHECKS_THAT_WERE_WRONG.md)** covers 5 checks that were wrong while this was being built, and how each one was caught.

---

## Limits

- **Accuracy:** it checks whether an export is internally consistent and complete. **Whether the right label was applied is a question about the data, and this tool can't answer it.**
- **Disagreements:** when 2 exports disagree, the cross-check shows where. It can't tell which one is right.
- **Not checked yet:** `iscrowd`; near-duplicate masks (frame `09_segmentation` in the portfolio holds a manual and an assisted mask of the same fish on purpose); keypoint records themselves, against their category's keypoint names, and their stored area beyond its sign; attributes; mask pixels across the 2 exports; text files in a package; category lists that differ between split files; and formats other than COCO and Datumaro.

My [annotation-export-qa](https://github.com/aridahsandodul/annotation-export-qa) repo covers Label Studio exports, audio coverage and CVAT video tracks.

MIT licensed.
