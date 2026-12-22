"""Checks on COCO exports.

Every finding carries a code from CODES. Per-file checks run on each JSON
document. Export-level checks run once over all of them, because a split
export (train, valid, test) is one delivery.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .geometry import (
    mask_extent,
    mask_pixels,
    mask_runs,
    polygon_area,
    polygon_extent,
    polygon_outline,
)
from .load import Part

DEFECT = "defect"
WARNING = "warning"

CODES: Dict[str, Tuple[str, str]] = {
    "missing-key": (DEFECT, "a record, or the file, lacks a required key"),
    "bad-value": (DEFECT, "an id, image size, file name, box, area or segmentation has the wrong type"),
    "duplicate-id": (DEFECT, "two records of the same kind share an id"),
    "duplicate-file-name": (DEFECT, "two image records share a file name, in one file or across split files"),
    "bad-reference": (DEFECT, "an annotation points to an image or category that is not declared"),
    "box-size": (DEFECT, "a box has zero or negative width or height"),
    "box-bounds": (DEFECT, "a box reaches outside its image"),
    "polygon-points": (DEFECT, "a polygon is not a list of coordinate lists, or a part has fewer than 3 points, an odd number of coordinates, or zero area"),
    "polygon-bounds": (DEFECT, "a polygon point lies outside its image"),
    "mask-rle": (DEFECT, "a mask's size differs from its image, its runs do not add up, it cannot be decoded, or it is empty"),
    "bbox-mismatch": (DEFECT, "the stored box does not match the polygon or mask"),
    "area-mismatch": (DEFECT, "the stored area does not match the box, polygon or mask"),
    "unused-category": (WARNING, "a category is declared but no annotation uses it"),
    "renamed-file": (WARNING, "an image file name follows an exporter's renaming pattern"),
    "split-export": (WARNING, "the export is split across several files"),
    "crosscheck-image": (DEFECT, "an image is in one export but not in the other"),
    "crosscheck-count": (DEFECT, "an image has a different number of annotations of one label and type in the two exports"),
}

# Tolerances in pixels. The README's "Tolerances" section gives the measurements behind them.
EPS = 1e-3  # floating-point noise in bounds checks
BBOX_TOLERANCE = 1.0  # stored box against the polygon or mask extent
MASK_AREA_TOLERANCE = 1.0  # stored area against the decoded pixel count


def outline_allowance(outline: float) -> float:
    """The largest area difference that drawing a shape onto pixels can explain:
    a band half a pixel wide along its outline, plus one pixel."""
    return 0.5 * outline + 1.0


# Exporter renaming patterns.
RENAME_PATTERNS = (
    # Roboflow: 04_polygon.jpg exported as 04_polygon_jpg.rf.<32 hex characters>.jpg.
    # Seen in one export, on 5 of its 5 file names.
    re.compile(r"^(?P<stem>.+)_(?P<ext>[A-Za-z0-9]+)\.rf\.[0-9a-f]{32}\.[A-Za-z0-9]+$"),
)

REQUIRED = {
    "images": ("id", "file_name", "width", "height"),
    "annotations": ("id", "image_id", "category_id", "bbox", "area"),
    "categories": ("id", "name"),
}
SINGULAR = {"images": "image", "annotations": "annotation", "categories": "category"}
KINDS = ("box", "polygon", "mask", "keypoints")


@dataclass(frozen=True)
class Finding:
    code: str
    part: str  # the file the record is in; "" when the finding is about the whole export
    record: str  # such as "annotation 5", "image 0" or "category 0 'fish'"
    message: str

    @property
    def severity(self) -> str:
        return CODES[self.code][0]


@dataclass
class Index:
    """The records of one file that are well-formed enough to check further."""

    part: str
    counts: Dict[str, int] = field(default_factory=dict)  # raw record counts per section
    images: Dict[Any, dict] = field(default_factory=dict)  # image id -> record
    sizes: Dict[Any, Tuple[float, float]] = field(default_factory=dict)  # image id -> (width, height)
    categories: Dict[Any, str] = field(default_factory=dict)  # category id -> name
    used_categories: Set[Any] = field(default_factory=set)
    annotations: List[dict] = field(default_factory=list)  # their image and category are declared


Add = Callable[[str, str, str], None]


def plural(n: int, word: str, many: Optional[str] = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"


def annotation_kind(ann: dict) -> str:
    """How an annotation reads: keypoints, mask, polygon or box."""
    if _has_keypoints(ann):
        return "keypoints"
    seg = ann.get("segmentation")
    if isinstance(seg, dict):
        return "mask"
    if isinstance(seg, list) and seg:
        return "polygon"
    return "box"


def audit(parts: Sequence[Part]) -> Tuple[List[Finding], List[Index]]:
    """Check every file of one export, then the export as a whole."""
    findings: List[Finding] = []
    indexes: List[Index] = []
    for part in parts:

        def add(code: str, record: str, message: str, _part: str = part.name) -> None:
            findings.append(Finding(code, _part, record, message))

        index = _index(part, add)
        _check_names(index, add)
        _check_geometry(index, add)
        indexes.append(index)
    findings.extend(_check_export(indexes))
    return findings, indexes


def describe(index: Index) -> str:
    """One line on what a file holds, such as '4 images, 4 categories, 12 annotations (...)'."""
    kinds = Counter(annotation_kind(ann) for ann in index.annotations)
    detail = ", ".join(f"{kind} {kinds[kind]}" for kind in KINDS if kinds[kind])
    counts = index.counts
    text = ", ".join(
        (
            plural(counts["images"], "image"),
            plural(counts["categories"], "category", "categories"),
            plural(counts["annotations"], "annotation"),
        )
    )
    return f"{text} ({detail})" if detail else text


# Helpers


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_id(value: object) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(value, str)


def _has_keypoints(ann: dict) -> bool:
    keypoints = ann.get("keypoints")
    return isinstance(keypoints, list) and len(keypoints) > 0


def _num(value: float) -> str:
    """A number as an integer when it is one, otherwise with two decimals."""
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def _box(box: Sequence[float]) -> str:
    return "[" + ", ".join(_num(v) for v in box) + "]"


def _area_message(stored: float, expected: float, what: str, bbox: Optional[Sequence[float]] = None) -> str:
    ratio = f" ({stored / expected:.2f}x)" if expected else ""
    text = f"stored area {_num(stored)}, {what} {_num(expected)}{ratio}"
    if bbox is not None and math.isclose(stored, bbox[2] * bbox[3], rel_tol=1e-3, abs_tol=1.0):
        text += "; the stored value is the box's width x height"
    return text


# Per-file checks


def _records(section: str, value: object, add: Add) -> Dict[Any, dict]:
    """The records of one section that have every required key and a usable,
    unique id, keyed by id. Everything else is reported."""
    kind = SINGULAR[section]
    if not isinstance(value, list):
        add("missing-key", "top level", f"no '{section}' list")
        return {}
    kept: Dict[Any, dict] = {}
    for position, record in enumerate(value):
        label = f"{section}[{position}]"
        if not isinstance(record, dict):
            add("bad-value", label, f"is a {type(record).__name__}, not an object")
            continue
        if _is_id(record.get("id")):
            label = f"{kind} {record['id']}"
        missing = [key for key in REQUIRED[section] if key not in record]
        if missing:
            add("missing-key", label, "no " + ", ".join(f"'{key}'" for key in missing))
            continue
        if not _is_id(record["id"]):
            add("bad-value", label, f"id {record['id']!r} is not an integer or a string")
            continue
        if record["id"] in kept:
            add("duplicate-id", label, f"an earlier {kind} in this file has the same id")
            continue
        kept[record["id"]] = record
    return kept


def _index(part: Part, add: Add) -> Index:
    data = part.data
    index = Index(part.name)
    for section in REQUIRED:
        raw = data.get(section)
        index.counts[section] = len(raw) if isinstance(raw, list) else 0

    index.images = _records("images", data.get("images"), add)
    for image_id, image in index.images.items():
        label = f"image {image_id}"
        if not isinstance(image["file_name"], str):
            add("bad-value", label, f"file_name {image['file_name']!r} is not a string")
        width, height = image["width"], image["height"]
        if _is_number(width) and _is_number(height) and width > 0 and height > 0:
            index.sizes[image_id] = (width, height)
        else:
            add("bad-value", label, f"width {width!r} and height {height!r} are not both positive numbers")

    for category_id, category in _records("categories", data.get("categories"), add).items():
        name = category["name"]
        if not isinstance(name, str):
            add("bad-value", f"category {category_id}", f"name {name!r} is not a string")
            name = repr(name)
        index.categories[category_id] = name

    # A category counts as used when any annotation record names it, even a record
    # that fails another check; otherwise one bad record makes its category look unused.
    raw_annotations = data.get("annotations")
    for ann in raw_annotations if isinstance(raw_annotations, list) else []:
        if isinstance(ann, dict) and _is_id(ann.get("category_id")) and ann["category_id"] in index.categories:
            index.used_categories.add(ann["category_id"])

    for annotation_id, ann in _records("annotations", data.get("annotations"), add).items():
        label = f"annotation {annotation_id}"
        linked = True
        for key, declared, kind in (
            ("image_id", index.images, "image"),
            ("category_id", index.categories, "category"),
        ):
            target = ann[key]
            if not _is_id(target):
                add("bad-value", label, f"{key} {target!r} is not an integer or a string")
                linked = False
            elif target not in declared:
                add("bad-reference", label, f"{key} {target!r}: no {kind} has that id")
                linked = False
        if linked:
            index.annotations.append(ann)
    return index


def _check_names(index: Index, add: Add) -> None:
    for image_id, image in index.images.items():
        name = image["file_name"]
        if not isinstance(name, str):
            continue
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        for pattern in RENAME_PATTERNS:
            match = pattern.match(base)
            if match:
                extra = image.get("extra")
                original = extra.get("name") if isinstance(extra, dict) else None
                if isinstance(original, str):
                    hint = f"its 'extra' field keeps the original name, '{original}'"
                else:
                    hint = f"the original name was probably '{match['stem']}.{match['ext']}'"
                add("renamed-file", f"image {image_id}", f"'{name}' follows an exporter's renaming pattern; {hint}")
                break


def _check_geometry(index: Index, add: Add) -> None:
    for ann in index.annotations:
        label = f"annotation {ann['id']}"
        bbox = ann["bbox"]
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(_is_number(v) for v in bbox)):
            add("bad-value", label, f"bbox {bbox!r} is not four numbers [x, y, width, height]")
            continue
        area = ann["area"]
        if not _is_number(area):
            add("bad-value", label, f"area {area!r} is not a number")
            area = None
        size = index.sizes.get(ann["image_id"])
        if size is None:
            continue  # the image's size is unusable, and that is reported already
        seg = ann.get("segmentation")
        if isinstance(seg, dict):
            _check_mask(seg, bbox, area, size, label, add)
        elif isinstance(seg, list) and seg:
            _check_polygon(seg, bbox, area, size, label, add)
        elif seg is None or seg == []:
            _check_box(bbox, None if _has_keypoints(ann) else area, size, label, add)
        else:
            add("bad-value", label, f"segmentation is a {type(seg).__name__}, not a list of polygons or an RLE object")


def _check_box(bbox: List[float], area: Optional[float], size: Tuple[float, float], label: str, add: Add) -> None:
    """A box with no polygon or mask. area is None when it is not to be checked."""
    x, y, w, h = bbox
    width, height = size
    if w <= 0 or h <= 0:
        add("box-size", label, f"box {_box(bbox)} has width {_num(w)} and height {_num(h)}")
        return
    if x < -EPS or y < -EPS or x + w > width + EPS or y + h > height + EPS:
        add("box-bounds", label, f"box {_box(bbox)} reaches outside the {_num(width)}x{_num(height)} image")
    if area is not None and abs(area - w * h) > outline_allowance(2 * (w + h)):
        add("area-mismatch", label, _area_message(area, w * h, "box width x height"))


def _check_polygon(
    parts: list, bbox: List[float], area: Optional[float], size: Tuple[float, float], label: str, add: Add
) -> None:
    width, height = size
    if not all(isinstance(part, list) for part in parts):
        add("polygon-points", label, "segmentation is not a list of polygons, each a list [x0, y0, x1, y1, ...]")
        return
    usable = True
    for number, part in enumerate(parts):
        where = f"polygon part {number}"
        if not all(_is_number(v) for v in part):
            add("polygon-points", label, f"{where} is not a flat list of numbers [x0, y0, x1, y1, ...]")
        elif len(part) % 2:
            add("polygon-points", label, f"{where} has an odd number of coordinates ({len(part)})")
        elif len(part) < 6:
            add("polygon-points", label, f"{where} has {plural(len(part) // 2, 'point')}; a polygon needs 3 or more")
        elif polygon_area(part) <= 1e-9:
            add("polygon-points", label, f"{where} has zero area")
        else:
            continue
        usable = False
    if not usable:
        return

    points = [(part[i], part[i + 1]) for part in parts for i in range(0, len(part), 2)]
    outside = [(px, py) for px, py in points if px < -EPS or py < -EPS or px > width + EPS or py > height + EPS]
    if outside:
        px, py = outside[0]
        add(
            "polygon-bounds",
            label,
            f"{len(outside)} of {len(points)} points lie outside the {_num(width)}x{_num(height)} image, "
            f"the first at ({_num(px)}, {_num(py)})",
        )
    extent = polygon_extent(parts)
    if max(abs(a - b) for a, b in zip(bbox, extent)) > BBOX_TOLERANCE:
        add("bbox-mismatch", label, f"stored box {_box(bbox)}, polygon extent {_box(extent)}")
    if area is not None:
        exact = sum(polygon_area(part) for part in parts)
        allowance = outline_allowance(sum(polygon_outline(part) for part in parts))
        if abs(area - exact) > allowance:
            add("area-mismatch", label, _area_message(area, exact, "polygon area", bbox))


def _check_mask(
    rle: dict, bbox: List[float], area: Optional[float], size: Tuple[float, float], label: str, add: Add
) -> None:
    width, height = size
    shape = rle.get("size")
    if not (
        isinstance(shape, list)
        and len(shape) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in shape)
    ):
        add("mask-rle", label, f"RLE size {shape!r} is not [height, width]")
        return
    mask_height, mask_width = shape
    if (mask_width, mask_height) != (width, height):
        add(
            "mask-rle",
            label,
            f"mask is {mask_width}x{mask_height} (RLE size is [height, width]), "
            f"image is {_num(width)}x{_num(height)}",
        )
        return
    try:
        runs = mask_runs(rle.get("counts"))
    except ValueError as exc:
        add("mask-rle", label, f"counts cannot be read: {exc}")
        return
    if sum(runs) != mask_width * mask_height:
        add(
            "mask-rle",
            label,
            f"runs add up to {sum(runs)} pixels; a {mask_width}x{mask_height} mask has {mask_width * mask_height}",
        )
        return
    extent = mask_extent(runs, mask_height)
    if extent is None:
        add("mask-rle", label, "the mask has no foreground pixels")
        return
    if max(abs(a - b) for a, b in zip(bbox, extent)) > BBOX_TOLERANCE:
        add("bbox-mismatch", label, f"stored box {_box(bbox)}, mask extent {_box(extent)}")
    if area is not None:
        pixels = mask_pixels(runs)
        if abs(area - pixels) > MASK_AREA_TOLERANCE:
            add("area-mismatch", label, _area_message(area, pixels, "mask pixel count", bbox))


# Export-level checks


def _check_export(indexes: List[Index]) -> List[Finding]:
    findings: List[Finding] = []
    files = len(indexes)

    # Messages name files as [1], [2], ... in the order they were given.
    by_name: Dict[str, List[Tuple[int, Any]]] = {}
    for number, index in enumerate(indexes, 1):
        for image_id, image in index.images.items():
            if isinstance(image["file_name"], str):
                by_name.setdefault(image["file_name"], []).append((number, image_id))
    for name, places in by_name.items():
        if len(places) > 1:
            one_file = len({number for number, _ in places}) == 1
            where = ", ".join(
                f"image {image_id}" + ("" if one_file else f" in [{number}]") for number, image_id in places
            )
            findings.append(
                Finding(
                    "duplicate-file-name",
                    indexes[places[0][0] - 1].part if one_file else "",
                    f"file '{name}'",
                    f"{len(places)} image records use this name: {where}",
                )
            )

    declared: Dict[str, List[Tuple[str, Any]]] = {}
    used: Set[str] = set()
    for index in indexes:
        used.update(index.categories[category_id] for category_id in index.used_categories)
        for category_id, name in index.categories.items():
            declared.setdefault(name, []).append((index.part, category_id))
    for name, places in declared.items():
        if name in used:
            continue
        part, category_id = places[0]
        record = f"category {category_id} '{name}'"
        if files == 1:
            findings.append(Finding("unused-category", part, record, "declared, but no annotation uses it"))
        else:
            in_files = len({p for p, _ in places})
            findings.append(
                Finding(
                    "unused-category",
                    "",
                    record,
                    f"declared in {in_files} of {files} files; no annotation in any of them uses it",
                )
            )

    if files > 1:
        described = "; ".join(
            f"[{number}] has {plural(index.counts['images'], 'image')} and "
            f"{plural(index.counts['annotations'], 'annotation')}"
            for number, index in enumerate(indexes, 1)
        )
        findings.append(Finding("split-export", "", f"{files} files", described))
    return findings
