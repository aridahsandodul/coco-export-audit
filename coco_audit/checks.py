"""Checks on COCO exports.

Every finding carries a code from CODES. Per-file checks run on each JSON
document. Export-level checks run once over all of them, because a split
export (train, valid, test) is one delivery.

A record with a defect is reported once for that defect and keeps every check
that does not need what it lacks: an annotation with a bad category is still
checked against its image, and one with a repeated id is still checked at all.
A finding never rests on a record that another finding already reports as
unusable.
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
    "bad-value": (
        DEFECT,
        "a record is not an object, or an id, image size, file name, category name, box, area or "
        "segmentation has the wrong type or an impossible value",
    ),
    "duplicate-id": (DEFECT, "two records of the same kind share an id"),
    "duplicate-file-name": (DEFECT, "two image records share a file name, in one file or across split files"),
    "bad-reference": (DEFECT, "an annotation points to an image or category that no record declares"),
    "box-size": (DEFECT, "a box has zero or negative width or height"),
    "box-bounds": (DEFECT, "a box reaches outside its image"),
    "polygon-points": (
        DEFECT,
        "a polygon is not a list of coordinate lists, or a part has fewer than 3 points, "
        "an odd number of coordinates, or zero area",
    ),
    "polygon-bounds": (DEFECT, "a polygon point lies outside its image"),
    "mask-rle": (
        DEFECT,
        "a mask's size differs from its image, its runs do not add up, it cannot be decoded, "
        "it is empty, or it is too large to check",
    ),
    "bbox-mismatch": (DEFECT, "an edge of the stored box is more than 1 pixel from the polygon or mask"),
    "area-mismatch": (DEFECT, "the stored area is zero or does not match the box, polygon or mask"),
    "unused-category": (WARNING, "a category is declared but no annotation uses it"),
    "renamed-file": (WARNING, "an image file name follows an exporter's renaming pattern"),
    "split-export": (WARNING, "the export is split across several files"),
    "crosscheck-image": (DEFECT, "an image is in one export but not in the other"),
    "crosscheck-count": (
        DEFECT,
        "an image has a different number of annotations of one label and type in the two exports",
    ),
}

# Tolerances in pixels. The README's "Tolerances" section gives the measurements behind them.
EPS = 1e-3  # floating-point noise in bounds checks
BBOX_TOLERANCE = 1.0  # each edge of the stored box against the polygon or mask extent
MASK_AREA_TOLERANCE = 1.0  # stored area against the decoded pixel count
# Above 2**53, floating-point numbers cannot hold every whole number, so pixel counts stop being exact.
MAX_MASK_PIXELS = 2 ** 53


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
KINDS = ("box", "polygon", "mask", "keypoints", "other")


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
class Section:
    """The records of one section of a file that are objects, with their ids."""

    records: List[Tuple[int, dict]] = field(default_factory=list)  # (position in the section, record)
    by_id: Dict[Any, dict] = field(default_factory=dict)  # id -> record, for ids only one record uses
    repeated: Set[Any] = field(default_factory=set)  # ids that more than one record uses

    def declares(self, record_id: Any) -> bool:
        return record_id in self.by_id or record_id in self.repeated


@dataclass
class Index:
    """What one file holds. A record with a defect stays in it, so that every
    check can use the parts of the record it needs."""

    part: str
    counts: Dict[str, int] = field(default_factory=dict)  # raw record counts per section
    images: Section = field(default_factory=Section)
    categories: Section = field(default_factory=Section)
    annotations: Section = field(default_factory=Section)
    sizes: Dict[Any, Tuple[float, float]] = field(default_factory=dict)  # image id -> (width, height), if usable
    used_categories: Set[Any] = field(default_factory=set)


Add = Callable[[str, str, str], None]


def plural(n: int, word: str, many: Optional[str] = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"


def is_id(value: object) -> bool:
    """An integer or a string. Booleans are not ids."""
    return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(value, str)


def annotation_kind(ann: dict) -> str:
    """How an annotation reads: keypoints, mask, polygon or box, or other when its
    segmentation is none of these."""
    if _has_keypoints(ann):
        return "keypoints"
    seg = ann.get("segmentation")
    if isinstance(seg, dict):
        return "mask"
    if isinstance(seg, list) and seg:
        return "polygon"
    if seg is None or seg == []:
        return "box"
    return "other"


def original_name(image: dict) -> Optional[Tuple[str, bool]]:
    """For an image whose file name follows an exporter's renaming pattern: the
    original name, and whether the record's 'extra' field keeps it (True) or it
    is read from the pattern (False). None for any other image."""
    name = image.get("file_name")
    if not isinstance(name, str):
        return None
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    for pattern in RENAME_PATTERNS:
        match = pattern.match(base)
        if match:
            extra = image.get("extra")
            kept = extra.get("name") if isinstance(extra, dict) else None
            if isinstance(kept, str):
                return kept, True
            return f"{match['stem']}.{match['ext']}", False
    return None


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
    kinds = Counter(annotation_kind(ann) for _, ann in index.annotations.records)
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
    """A finite number that converts to a float. Booleans are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large to be a float
        return False


def _has_keypoints(ann: dict) -> bool:
    keypoints = ann.get("keypoints")
    return isinstance(keypoints, list) and len(keypoints) > 0


def _num(value: float) -> str:
    """A number as an integer when it is one, otherwise with two decimals. A number
    too large to hold exactly as a float is shown in short form, such as 1e+200."""
    if abs(value) >= 1e15:
        return f"{value:.6g}"
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def _count(n: int) -> str:
    """A whole number from a mask, which a malformed file can make too long to print."""
    return str(n) if n < 10 ** 18 else "more than 10^18"


def _shown(value: object) -> str:
    """A value from the file, as Python writes it, cut short when it is long."""
    try:
        text = repr(value)
    except RecursionError:
        return "(a value nested too deeply to show)"
    return text if len(text) <= 60 else text[:57] + "..."


def _json_type(value: object) -> str:
    """The JSON name of a value's type, with its article: 'a string', 'an object', 'null'."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, dict):
        return "an object"
    return "a " + type(value).__name__


def _box(box: Sequence[float]) -> str:
    return "[" + ", ".join(_num(v) for v in box) + "]"


def _edges(box: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = box
    return (x, y, x + w, y + h)


def _off(bbox: Sequence[float], extent: Sequence[float]) -> bool:
    """Whether an edge of the stored box is more than BBOX_TOLERANCE from the extent."""
    return max(abs(a - b) for a, b in zip(_edges(bbox), _edges(extent))) > BBOX_TOLERANCE


def _area_message(stored: float, expected: float, what: str, bbox: Optional[Sequence[float]] = None) -> str:
    ratio = f" ({stored / expected:.2f}x)" if expected else ""
    text = f"stored area {_num(stored)}, {what} {_num(expected)}{ratio}"
    if bbox is not None and stored > 0 and math.isclose(stored, bbox[2] * bbox[3], rel_tol=1e-3, abs_tol=1.0):
        text += "; the stored value is the box's width x height"
    return text


def _label(section: str, position: int, record: dict, repeated: Set[Any]) -> str:
    """How findings name a record: 'annotation 5', or by its position in the file when
    its id is unusable ('annotations[3]') or repeated ('annotation 5 (annotations[3])')."""
    record_id = record.get("id")
    if not is_id(record_id):
        return f"{section}[{position}]"
    label = f"{SINGULAR[section]} {record_id}"
    return f"{label} ({section}[{position}])" if record_id in repeated else label


# Per-file checks


def _scan(section: str, data: dict, add: Add) -> Section:
    """The records of one section that are objects, with their ids. Reports a missing
    or unusable section, records that are not objects, missing keys, unusable ids and
    repeated ids."""
    scanned = Section()
    if section not in data:
        add("missing-key", "top level", f"no '{section}' list")
        return scanned
    value = data[section]
    if not isinstance(value, list):
        add("bad-value", "top level", f"'{section}' is {_json_type(value)}, not a list")
        return scanned
    uses: Counter = Counter()
    for position, record in enumerate(value):
        if isinstance(record, dict):
            scanned.records.append((position, record))
            if is_id(record.get("id")):
                uses[record["id"]] += 1
        else:
            add("bad-value", f"{section}[{position}]", f"is {_json_type(record)}, not an object")
    scanned.repeated = {record_id for record_id, n in uses.items() if n > 1}
    earlier: Set[Any] = set()
    for position, record in scanned.records:
        label = _label(section, position, record, scanned.repeated)
        missing = [key for key in REQUIRED[section] if key not in record]
        if missing:
            add("missing-key", label, "no " + ", ".join(f"'{key}'" for key in missing))
        record_id = record.get("id")
        if "id" in record and not is_id(record_id):
            add("bad-value", label, f"id {_shown(record_id)} is not an integer or a string")
        elif record_id in scanned.repeated:
            if record_id in earlier:
                add("duplicate-id", label, f"an earlier {SINGULAR[section]} in this file has the same id")
            earlier.add(record_id)
        elif is_id(record_id):
            scanned.by_id[record_id] = record
    return scanned


def _index(part: Part, add: Add) -> Index:
    data = part.data
    index = Index(part.name)
    for section in REQUIRED:
        raw = data.get(section)
        index.counts[section] = len(raw) if isinstance(raw, list) else 0

    index.images = _scan("images", data, add)
    for position, image in index.images.records:
        label = _label("images", position, image, index.images.repeated)
        if "file_name" in image and not isinstance(image["file_name"], str):
            add("bad-value", label, f"file_name {_shown(image['file_name'])} is not a string")
        if "width" in image and "height" in image:
            width, height = image["width"], image["height"]
            if _is_number(width) and _is_number(height) and width > 0 and height > 0:
                if is_id(image.get("id")) and image["id"] in index.images.by_id:
                    index.sizes[image["id"]] = (float(width), float(height))
            else:
                add(
                    "bad-value",
                    label,
                    f"width {_shown(width)} and height {_shown(height)} are not both positive numbers",
                )

    index.categories = _scan("categories", data, add)
    for position, category in index.categories.records:
        if "name" in category and not isinstance(category["name"], str):
            label = _label("categories", position, category, index.categories.repeated)
            add("bad-value", label, f"name {_shown(category['name'])} is not a string")

    index.annotations = _scan("annotations", data, add)
    for position, ann in index.annotations.records:
        # A category counts as used when any annotation record names it, even a record
        # that fails another check; otherwise one bad record makes its category look unused.
        category_id = ann.get("category_id")
        if is_id(category_id) and category_id in index.categories.by_id:
            index.used_categories.add(category_id)
        label = _label("annotations", position, ann, index.annotations.repeated)
        for key, section, kind in (
            ("image_id", index.images, "image"),
            ("category_id", index.categories, "category"),
        ):
            if key not in ann:
                continue  # reported as a missing key
            target = ann[key]
            if not is_id(target):
                add("bad-value", label, f"{key} {_shown(target)} is not an integer or a string")
            elif not section.declares(target):
                add("bad-reference", label, f"{key} {_shown(target)}: no {kind} has that id")
    return index


def _check_names(index: Index, add: Add) -> None:
    for position, image in index.images.records:
        renamed = original_name(image)
        if renamed is None:
            continue
        original, kept = renamed
        if kept:
            hint = f"its 'extra' field keeps the original name, '{original}'"
        else:
            hint = f"the original name was probably '{original}'"
        label = _label("images", position, image, index.images.repeated)
        add("renamed-file", label, f"'{image['file_name']}' follows an exporter's renaming pattern; {hint}")


def _usable_box(ann: dict, label: str, add: Add) -> Optional[List[float]]:
    """The stored box as four floats, or None when it is missing (reported as a
    missing key) or unusable (reported here)."""
    if "bbox" not in ann:
        return None
    bbox = ann["bbox"]
    if isinstance(bbox, list) and len(bbox) == 4 and all(_is_number(v) for v in bbox):
        return [float(v) for v in bbox]
    add("bad-value", label, f"bbox {_shown(bbox)} is not four numbers [x, y, width, height]")
    return None


def _usable_area(ann: dict, label: str, add: Add) -> Optional[float]:
    """The stored area as a float, or None when it is missing or unusable."""
    if "area" not in ann:
        return None
    area = ann["area"]
    if not _is_number(area):
        add("bad-value", label, f"area {_shown(area)} is not a number")
        return None
    if area < 0:
        add("bad-value", label, f"area {_num(area)} is negative")
        return None
    return float(area)


def _check_geometry(index: Index, add: Add) -> None:
    for position, ann in index.annotations.records:
        label = _label("annotations", position, ann, index.annotations.repeated)
        bbox = _usable_box(ann, label, add)
        area = _usable_area(ann, label, add)
        image_id = ann.get("image_id")
        # None when the image is undeclared, repeated or has an unusable size: each is reported already.
        size = index.sizes.get(image_id) if is_id(image_id) else None
        seg = ann.get("segmentation")
        if isinstance(seg, dict):
            _check_mask(seg, bbox, area, size, label, add)
        elif isinstance(seg, list) and seg:
            _check_polygon(seg, bbox, area, size, label, add)
        elif seg is None or seg == []:
            _check_box(bbox, None if _has_keypoints(ann) else area, size, label, add)
        else:
            add("bad-value", label, f"segmentation is {_json_type(seg)}, not a list of polygons or an RLE object")


def _check_box(
    bbox: Optional[List[float]],
    area: Optional[float],
    size: Optional[Tuple[float, float]],
    label: str,
    add: Add,
) -> None:
    """A box with no polygon or mask. area is None when it is not to be checked."""
    if bbox is None:
        return
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        add("box-size", label, f"box {_box(bbox)} has width {_num(w)} and height {_num(h)}")
        return
    if size is not None:
        width, height = size
        if x < -EPS or y < -EPS or x + w > width + EPS or y + h > height + EPS:
            add("box-bounds", label, f"box {_box(bbox)} reaches outside the {_num(width)}x{_num(height)} image")
    if area is not None and (area == 0 or abs(area - w * h) > outline_allowance(2 * (w + h))):
        add("area-mismatch", label, _area_message(area, w * h, "box width x height"))


def _check_polygon(
    parts: list,
    bbox: Optional[List[float]],
    area: Optional[float],
    size: Optional[Tuple[float, float]],
    label: str,
    add: Add,
) -> None:
    if not all(isinstance(part, list) for part in parts):
        add("polygon-points", label, "segmentation is not a list of polygons, each a list [x0, y0, x1, y1, ...]")
        return
    usable: List[List[float]] = []
    for number, part in enumerate(parts):
        where = f"polygon part {number}"
        if not all(_is_number(v) for v in part):
            add("polygon-points", label, f"{where} is not a flat list of numbers [x0, y0, x1, y1, ...]")
        elif len(part) % 2:
            add("polygon-points", label, f"{where} has an odd number of coordinates ({len(part)})")
        elif len(part) < 6:
            add("polygon-points", label, f"{where} has {plural(len(part) // 2, 'point')}; a polygon needs 3 or more")
        else:
            coordinates = [float(v) for v in part]
            if polygon_area(coordinates) <= 1e-9:
                add("polygon-points", label, f"{where} has zero area")
            else:
                usable.append(coordinates)
    if len(usable) < len(parts):
        return

    if size is not None:
        width, height = size
        points = [(part[i], part[i + 1]) for part in usable for i in range(0, len(part), 2)]
        outside = [(px, py) for px, py in points if px < -EPS or py < -EPS or px > width + EPS or py > height + EPS]
        if outside:
            px, py = outside[0]
            add(
                "polygon-bounds",
                label,
                f"{len(outside)} of {len(points)} points lie outside the {_num(width)}x{_num(height)} image, "
                f"the first at ({_num(px)}, {_num(py)})",
            )
    if bbox is not None:
        extent = polygon_extent(usable)
        if _off(bbox, extent):
            add("bbox-mismatch", label, f"stored box {_box(bbox)}, polygon extent {_box(extent)}")
    if area is not None:
        exact = sum(polygon_area(part) for part in usable)
        allowance = outline_allowance(sum(polygon_outline(part) for part in usable))
        if area == 0 or abs(area - exact) > allowance:
            add("area-mismatch", label, _area_message(area, exact, "polygon area", bbox))


def _check_mask(
    rle: dict,
    bbox: Optional[List[float]],
    area: Optional[float],
    size: Optional[Tuple[float, float]],
    label: str,
    add: Add,
) -> None:
    shape = rle.get("size")
    if not (
        isinstance(shape, list)
        and len(shape) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in shape)
    ):
        add("mask-rle", label, f"RLE size {_shown(shape)} is not [height, width]")
        return
    mask_height, mask_width = shape
    if size is not None and (mask_width, mask_height) != size:
        width, height = size
        add(
            "mask-rle",
            label,
            f"mask is {_count(mask_width)}x{_count(mask_height)} (RLE size is [height, width]), "
            f"image is {_num(width)}x{_num(height)}",
        )
        return
    total = mask_width * mask_height
    if total > MAX_MASK_PIXELS:
        add("mask-rle", label, f"a {_count(mask_width)}x{_count(mask_height)} mask is too large to check")
        return
    try:
        runs = mask_runs(rle.get("counts"))
    except ValueError as exc:
        add("mask-rle", label, f"counts cannot be read: {exc}")
        return
    if sum(runs) != total:
        add(
            "mask-rle",
            label,
            f"runs add up to {_count(sum(runs))} pixels; a {mask_width}x{mask_height} mask has {total}",
        )
        return
    extent = mask_extent(runs, mask_height)
    if extent is None:
        add("mask-rle", label, "the mask has no foreground pixels")
        return
    if bbox is not None and _off(bbox, extent):
        add("bbox-mismatch", label, f"stored box {_box(bbox)}, mask extent {_box(extent)}")
    if area is not None:
        pixels = mask_pixels(runs)
        if area == 0 or abs(area - pixels) > MASK_AREA_TOLERANCE:
            add("area-mismatch", label, _area_message(area, pixels, "mask pixel count", bbox))


# Export-level checks


def _check_export(indexes: List[Index]) -> List[Finding]:
    findings: List[Finding] = []
    files = len(indexes)

    # Messages name files as [1], [2], ... in the order they were given.
    by_name: Dict[str, List[Tuple[int, str]]] = {}
    for number, index in enumerate(indexes, 1):
        for position, image in index.images.records:
            name = image.get("file_name")
            if isinstance(name, str):
                label = _label("images", position, image, index.images.repeated)
                by_name.setdefault(name, []).append((number, label))
    for name, places in by_name.items():
        if len(places) > 1:
            one_file = len({number for number, _ in places}) == 1
            where = ", ".join(label + ("" if one_file else f" in [{number}]") for number, label in places)
            findings.append(
                Finding(
                    "duplicate-file-name",
                    indexes[places[0][0] - 1].part if one_file else "",
                    f"file '{name}'",
                    f"{len(places)} image records use this name: {where}",
                )
            )

    # A category is its name and its id: in a split export each file declares the
    # same list, and one file can declare two ids under one name.
    declared: Dict[Tuple[Optional[str], Any], List[str]] = {}
    used: Set[Tuple[Optional[str], Any]] = set()
    for index in indexes:
        for category_id, category in index.categories.by_id.items():
            name = None  # a category with no name is reported as a missing key
            if "name" in category:
                name = category["name"] if isinstance(category["name"], str) else _shown(category["name"])
            declared.setdefault((name, category_id), []).append(index.part)
            if category_id in index.used_categories:
                used.add((name, category_id))
    for (name, category_id), in_parts in declared.items():
        if (name, category_id) in used:
            continue
        record = f"category {category_id}" + ("" if name is None else f" '{name}'")
        if files == 1:
            findings.append(Finding("unused-category", in_parts[0], record, "declared, but no annotation uses it"))
        else:
            findings.append(
                Finding(
                    "unused-category",
                    "",
                    record,
                    f"declared in {len(set(in_parts))} of {files} files; no annotation in any of them uses it",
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
